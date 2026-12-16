"""Register external observation series and bind them to model gridcell outputs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import logging

import pandas as pd

from .metadata import OutputMetadata, _metadata_for, _MONTHS, _output_id, get_output_metadata

_logger = logging.getLogger(__name__)
_OBSERVATION_MESSAGES = "observation_messages"
_MATCH_KEYS = ["site", "output", "variable"]
_INPUT_COLUMNS = ["site", "Date", "value"]


@dataclass(frozen=True)
class _Source:
    label: str
    quantity: str
    units: str
    temporal_resolution: str
    load: Callable[[], pd.DataFrame]


@dataclass(frozen=True)
class _Binding:
    source_id: str
    output: str
    column: str
    reference: bool


def _text(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _normalise_observations(frame: pd.DataFrame, resolution: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique or not set(_INPUT_COLUMNS) <= set(frame):
        raise ValueError("expected a DataFrame with unique columns including site, Date, and value")
    if not frame["site"].map(lambda site: isinstance(site, str) and bool(site.strip())).all():
        raise ValueError("site must contain non-empty site names")
    dates = pd.to_datetime(frame["Date"].astype(str), format="mixed")
    if dates.isna().any() or dates.dt.tz is not None:
        raise ValueError("Date must contain valid timezone-naive dates or timestamps")
    if resolution == "annual":
        dates = dates.dt.to_period("Y").dt.end_time.dt.normalize()
    elif resolution == "monthly":
        dates = dates.dt.to_period("M").dt.start_time
    elif resolution == "daily":
        dates = dates.dt.normalize()
    result = frame[_INPUT_COLUMNS].assign(Date=dates, value=pd.to_numeric(frame["value"]))
    if result.duplicated(["site", "Date"]).any():
        raise ValueError("expected at most one observation per site and date at the declared resolution")
    return result


class ObservationRegistry:
    """A caller-owned collection of external gridcell observation series."""

    def __init__(self) -> None:
        self._sources: dict[str, _Source] = {}
        self._bindings: dict[tuple[str, str, str], _Binding] = {}

    def register(self, source_id: str, *, quantity: str, temporal_resolution: str, units: str,
                 data: pd.DataFrame | Callable[[], pd.DataFrame], label: str | None = None,
                 aggregation_level: str = "gridcell") -> None:
        """Register a frame or a lazy reader with ``site``, ``Date``, and ``value`` columns.

        Register each quantity or product under its own ID. Readers are called
        once per read when a bound series is selected. The registry snapshots
        frames supplied directly. Daily, monthly and annual dates are placed
        at midnight, the first of the month and the last day of the year,
        respectively.
        """
        source_id = _text(source_id, "source_id")
        if source_id in self._sources:
            raise ValueError(f"An observation source with ID {source_id!r} is already registered")
        if aggregation_level != "gridcell":
            raise ValueError("Observations must use gridcell aggregation")
        resolution = _text(temporal_resolution, "temporal_resolution").lower()
        name = source_id if label is None else _text(label, "label")
        quantity, units = _text(quantity, "quantity"), _text(units, "units")
        if isinstance(data, pd.DataFrame):
            frame = self._normalise(source_id, data, resolution)

            def load() -> pd.DataFrame:
                return frame
        elif callable(data):
            def load() -> pd.DataFrame:
                try:
                    loaded = data()
                except Exception as exc:
                    raise ValueError(f"Could not read observation source {source_id!r}: {exc}") from exc
                return self._normalise(source_id, loaded, resolution)
        else:
            raise TypeError("data must be a pandas DataFrame or a callable returning one")
        self._sources[source_id] = _Source(name, quantity, units, resolution, load)

    @staticmethod
    def _normalise(source_id: str, frame: pd.DataFrame, resolution: str) -> pd.DataFrame:
        try:
            return _normalise_observations(frame, resolution)
        except (TypeError, ValueError, AttributeError) as exc:
            raise ValueError(f"Invalid observation source {source_id!r}: {exc}") from exc

    def bind(self, source_id: str, *, output: str, column: str, reference: bool = False) -> None:
        """Bind a registered source to one model output and column.

        Use ``reference=True`` to display measurements with different sampling
        as a gridcell reference. Units must match for every binding.
        """
        if source_id not in self._sources:
            raise ValueError(f"Unknown observation source {source_id!r}")
        output = _output_id(_text(output, "output"))
        column = _text(column, "column")
        entry = get_output_metadata(output)
        if entry and entry.aggregation_level != "gridcell":
            raise ValueError(f"Observation {source_id!r} requires a gridcell output. "
                             f"{output!r} is {entry.aggregation_level}-level.")
        if not isinstance(reference, bool):
            raise TypeError("reference must be a bool")
        self._bindings[source_id, output, column] = _Binding(source_id, output, column, reference)

    def _bound_outputs(self) -> set[str]:
        return {binding.output for binding in self._bindings.values()}

    def _targets_monthly_series(self, output: str) -> bool:
        output_id = _output_id(output)
        return any(binding.output == output_id and binding.column == "monthly"
                   for binding in self._bindings.values())


def _model_rows(data: pd.DataFrame) -> pd.DataFrame:
    return data.loc[data["source_kind"].eq("model")] if "source_kind" in data else data


def _gridcell_rows(data: pd.DataFrame) -> pd.DataFrame:
    dimensions = [dimension for dimension in ("stand", "patch", "pft", "indiv", "layer") if dimension in data]
    return data.loc[data[dimensions].isna().all(axis=1)] if dimensions else data


def _unavailable_reason(source: _Source, binding: _Binding, metadata: OutputMetadata | None) -> str | None:
    if metadata is None or metadata.aggregation_level != "gridcell":
        return "the model target needs gridcell output metadata"
    resolution = metadata.temporal_resolution.strip().lower()
    if (resolution == "monthly" and binding.column != "monthly"
            and all(month in metadata.column_units for month in _MONTHS)):
        return "bind the 'monthly' series to compare values from this monthly output"
    units = metadata.units_for(binding.column).strip()
    if units != source.units:
        return (f"units differ (observation {source.units!r}, model {units!r})" if units
                else f"model units are missing (observation units {source.units!r})")
    if not binding.reference and source.temporal_resolution != resolution:
        return f"temporal resolutions differ (observation {source.temporal_resolution!r}, model {resolution!r})"
    return None


def _append_observations(data: pd.DataFrame, registry: ObservationRegistry,
                         metadata: Mapping[str, OutputMetadata] | None) -> pd.DataFrame:
    model = data.assign(source_kind="model", observation_id=None, observation_label=None, quantity=None,
                        temporal_resolution=None, units=None)
    if data.empty:
        return model

    outputs = _metadata_for(data["output"].unique(), metadata)
    series = data[["output", "variable"]]
    model_units = {}
    for output, column in series.drop_duplicates().itertuples(index=False, name=None):
        entry = outputs[output]
        model_units[output, column] = entry.units_for(column).strip() if entry else ""
    model["units"] = pd.MultiIndex.from_frame(series).map(model_units)
    model["temporal_resolution"] = data["output"].map(
        {output: entry.temporal_resolution for output, entry in outputs.items() if entry}
    )
    targets = _gridcell_rows(data)[_MATCH_KEYS].drop_duplicates().dropna(subset=["site"])
    by_binding = {(_output_id(output), column): (output, rows["site"].unique())
                  for (output, column), rows in targets.groupby(["output", "variable"], sort=False)}
    frames, loaded, messages = [], {}, []
    for binding in registry._bindings.values():
        target = by_binding.get((binding.output, binding.column))
        if target is None:
            continue
        output, sites = target
        source = registry._sources[binding.source_id]
        if binding.source_id not in loaded:
            loaded[binding.source_id] = source.load()
        observations = loaded[binding.source_id]
        rows = observations.loc[observations["site"].isin(sites)]
        if rows.empty:
            continue
        if reason := _unavailable_reason(source, binding, outputs[output]):
            message = f"Skipping observation {binding.source_id!r} for {output}.{binding.column}: {reason}"
            _logger.warning("%s", message)
            messages.append(message)
            continue
        frames.append(rows.assign(output=output, variable=binding.column, source_kind="observation",
                                  observation_id=binding.source_id, observation_label=source.label,
                                  quantity=source.quantity, temporal_resolution=source.temporal_resolution,
                                  units=source.units))

    result = pd.concat([model, *frames], ignore_index=True) if frames else model
    if messages:
        result.attrs[_OBSERVATION_MESSAGES] = tuple(messages)
    return result
