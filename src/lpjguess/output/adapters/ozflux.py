"""Adapters for observation CSVs from TERN OzFlux sites."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import logging
from functools import partial
from pathlib import Path

import pandas as pd

from ..metadata import get_output_metadata
from ..observations import ObservationRegistry


__all__ = ["GRIDCELL_METADATA", "SOURCE_IDS", "load_observation", "register_observations"]

_LOGGER = logging.getLogger(__name__)
_CARBON_UNITS = "kgC/m2/day"


@dataclass(frozen=True)
class _Series:
    file: str
    variable: str
    quantity: str
    units: str | None
    resolution: str
    label: str
    date_column: str = "date"
    selector: tuple[str, str] | None = None
    visit: int | None = None
    scale: float = 1.0


_SERIES = {
    "modis-lai": _Series("OzFlux-sites-LAI-MYD15A2H-006-results.csv.gz", "lai", "lai", "m2/m2",
                         "8-day", "MODIS LAI (8-day)"),
    "tern-pai-dcp": _Series("TERNlai_ozflux.csv.gz", "PAI", "pai", "m2/m2", "irregular", "TERN PAI (DCP)",
                            date_column="Date", selector=("method", "dcp")),
    "tern-pai-dhp": _Series("TERNlai_ozflux.csv.gz", "PAI", "pai", "m2/m2", "irregular", "TERN PAI (DHP)",
                            date_column="Date", selector=("method", "dhp")),
    "eucface-soil-water": _Series("EucFACE_soil_moisture_1m_sitecol.csv.gz", "swc.sum", "soil_water_1m", "mm",
                                 "irregular", "EucFACE soil water (1 m, ambient)", date_column="Date",
                                 selector=("Location", "Ambient")),
    "flux-gpp": _Series("flux/gpp_solo.csv.gz", "gpp_solo", "gpp", _CARBON_UNITS,
                         "daily", "OzFlux GPP (SOLO)", scale=0.001),
    "flux-nee": _Series("flux/nee_solo.csv.gz", "nee_solo", "nee", _CARBON_UNITS,
                         "daily", "OzFlux NEE (SOLO)", scale=0.001),
    "flux-reco": _Series("flux/er_solo.csv.gz", "er_solo", "reco", _CARBON_UNITS,
                          "daily", "OzFlux ecosystem respiration (SOLO)", scale=0.001),
    "flux-et": _Series("flux/et.csv.gz", "et", "et", "mm", "daily", "OzFlux daily ET"),
    "flux-aet": _Series("flux/aet.csv.gz", "aet", "et", "mm/year", "annual", "OzFlux annual ET"),
    "flux-pr": _Series("flux/pr.csv.gz", "pr", "precipitation", "mm", "daily", "OzFlux precipitation"),
    "flux-rsds": _Series("flux/rsds.csv.gz", "rsds", "shortwave_radiation", "W/m2", "daily", "OzFlux shortwave radiation"),
    "flux-temp": _Series("flux/temp.csv.gz", "temp", "air_temperature", "degC", "daily", "OzFlux air temperature"),
    "flux-sws": _Series("flux/sws.csv.gz", "sws", "volumetric_soil_water", "m3/m3", "daily", "OzFlux soil water content"),
    "gosif-gpp": _Series("gosif/gosif_gpp.csv.gz", "gpp", "gpp", _CARBON_UNITS,
                          "8-day", "GOSIF GPP (8-day mean rate)", scale=0.001),
    "smips-et": _Series("smips/et.csv.gz", "ETa", "et", None, "monthly", "SMIPS ET"),
    "smips-sw": _Series("smips/sw.csv.gz", "totalbucket", "soil_water_90cm", None, "daily", "SMIPS soil water (90 cm)"),
    "smips-swindex": _Series("smips/swindex.csv.gz", "SMindex", "soil_water_index", "0-1", "daily",
                            "SMIPS soil moisture index"),
}

# Some inventory visits share a site and date. Keep distinct measurements as
# separate references because the exported CSVs omit plot IDs and plot weights.
_INVENTORY = (
    ("ba", "ba", "basal_area", "m2/ha", "Basal area"),
    ("diameter", "diameter", "quadratic_mean_stem_diameter", "m", "Quadratic mean stem diameter"),
    ("diameter", "diameter_90p", "stem_diameter_p90", "m", "Stem diameter (90th percentile)"),
    ("height", "height", "mean_tree_height", "m", "Mean tree height"),
    ("height", "height_90p", "tree_height_p90", "m", "Tree height (90th percentile)"),
    ("live_biomass", "live_biomass", "aboveground_live_tree_biomass", "kg/m2", "Above-ground live tree biomass"),
    ("dead_biomass", "dead_biomass", "aboveground_dead_biomass", "kg/m2", "Above-ground dead biomass"),
)
for file, variable, quantity, units, label in _INVENTORY:
    source_id = f"inventory-{variable.replace('_', '-')}"
    _SERIES[source_id] = _Series(f"inventory/{file}.csv.gz", variable, quantity, units, "irregular",
                                 f"Inventory {label.lower()}", visit=0)
    if file != "dead_biomass":
        _SERIES[f"{source_id}-repeat"] = _Series(
            f"inventory/{file}.csv.gz", variable, quantity, units, "irregular",
            f"Inventory {label.lower()} (additional same-day reading)", visit=1,
        )


SOURCE_IDS = tuple(_SERIES)

_DEFAULT_BINDINGS = {
    "modis-lai": ("dlai", "Total", True),
    "tern-pai-dcp": ("dlai", "Total", True),
    "tern-pai-dhp": ("dlai", "Total", True),
    "flux-gpp": ("dgpp", "Total", False),
    "flux-nee": ("dnee", "NEE", False),
    "flux-reco": ("dreco", "Reco", False),
    "flux-et": ("et", "total", False),
    "gosif-gpp": ("dgpp", "Total", True),
    "inventory-live-biomass": ("agb_tree", "total", True),
    "inventory-ba": ("tree_structure", "basal_area", True),
    "inventory-height": ("tree_structure", "height_mean", True),
    "inventory-height-90p": ("tree_structure", "height_p90", True),
    "inventory-diameter": ("tree_structure", "diam_qmd", True),
    "inventory-diameter-90p": ("tree_structure", "diam_p90", True),
}

# Retained for callers that explicitly pass the adapter's metadata to read or plot.
GRIDCELL_METADATA = {
    output: entry for output, _, _ in _DEFAULT_BINDINGS.values()
    if (entry := get_output_metadata(output)) is not None
}


def load_observation(source_id: str, data_dir: str | Path) -> pd.DataFrame:
    """Read a single source into site, Date, and value columns."""
    series = _SERIES[source_id]
    path = Path(data_dir).expanduser() / series.file
    columns = ["site", series.date_column, series.variable]
    if series.selector is not None:
        columns.append(series.selector[0])
    data = pd.read_csv(path, usecols=columns, dtype={series.date_column: "string"})
    data = data.rename(columns={series.date_column: "Date", series.variable: "value"})
    if series.selector is not None:
        field, expected = series.selector
        data = data.loc[data[field].eq(expected)].copy()
    if series.resolution == "annual":
        data["Date"] = data["Date"] + "-12-31"
    data["Date"] = pd.to_datetime(data["Date"], format="%Y-%m-%d")
    if series.visit is not None:
        data = data[["site", "Date", "value"]].dropna(subset=["value"]).drop_duplicates()
        visit = data.groupby(["site", "Date"], sort=False).cumcount()
        if visit.ge(2).any():
            raise ValueError(f"{series.file} has more than two distinct readings for one site and date")
        data = data.loc[visit.eq(series.visit)]
    result = data[["site", "Date", "value"]].reset_index(drop=True)
    if series.scale != 1.0:
        result["value"] *= series.scale
    return result


def register_observations(
    registry: ObservationRegistry,
    data_dir: str | Path,
    *,
    sources: Iterable[str] | str | None = None,
    source_units: Mapping[str, str] | None = None,
    bind_defaults: bool = True,
) -> ObservationRegistry:
    """Register lazy readers for a downloaded OzFlux observation directory.

    Select IDs from SOURCE_IDS or omit sources to use all CSV series with
    declared units. Supply source_units for SMIPS ET and soil water storage.
    MODIS LAI and both TERN PAI methods serve as separate references for dlai.Total.
    Inventory visits provide separate references for tree_structure and agb_tree.
    Daily OzFlux ET matches et.total, including evaporation, transpiration and interception.
    With no explicit sources, only files present in data_dir get default bindings.
    Set bind_defaults=False to supply your own model bindings. Return registry.
    """
    source_units = source_units or {}
    if sources is None:
        sources_to_register = SOURCE_IDS
    else:
        sources_to_register = (sources,) if isinstance(sources, str) else sources
    entries = []
    for source_id in dict.fromkeys(sources_to_register):
        series = _SERIES[source_id]
        if series.units is not None and source_id in source_units and source_units[source_id] != series.units:
            raise ValueError(f"{source_id} already declares units {series.units!r}")
        units = series.units or source_units.get(source_id)
        if not units:
            if sources is not None:
                raise ValueError(f"Pass source_units for {source_id!r}; its units are unspecified")
            _LOGGER.info("Supply source_units for %s to register it", source_id)
            continue
        entries.append((source_id, series, units))

    root = Path(data_dir).expanduser().resolve()
    for source_id, series, units in entries:
        registry.register(
            source_id, quantity=series.quantity, units=units, temporal_resolution=series.resolution,
            label=series.label, data=partial(load_observation, source_id, root),
        )
        # Additional visits compare against the same model column as the first visit.
        binding = _DEFAULT_BINDINGS.get(source_id.removesuffix("-repeat"))
        if bind_defaults and binding and (sources is not None or (root / series.file).is_file()):
            output, column, reference = binding
            registry.bind(source_id, output=output, column=column, reference=reference)
    return registry
