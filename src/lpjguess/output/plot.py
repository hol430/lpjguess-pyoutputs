from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd
from plotnine import (aes, facet_wrap, geom_line, geom_point, ggplot, labs, scale_colour_discrete,
                      scale_linetype_manual, scale_shape_manual, theme, theme_bw)

from ._labels import PlotLabels, _soil_labels
from .metadata import OutputMetadata
from .observations import ObservationRegistry, _gridcell_rows, _MATCH_KEYS, _model_rows
from .read import RepoPath, _STALE_THRESHOLD, read_dave


_DIMENSIONS = {
    "column": "Column", "site": "Site", "output": "Output", "repo": "Source",
    "patch": "Patch", "stand": "Stand", "pft": "PFT", "indiv": "Individual",
    "layer": "Layer", "Lon": "Longitude", "Lat": "Latitude",
}
_RUNNER_DIMENSIONS = {
    "instruction_file": "Instruction file", "simulation": "Simulation", "run_id": "Run",
    **{name: title for name, title in _DIMENSIONS.items() if name not in ("repo", "site")},
}
_SERIES_COLUMNS = (
    "run_id", "repo", "site", "output", "variable", "Lon", "Lat", "stand", "patch", "pft", "indiv", "layer",
)
_OBSERVATION_STYLES = {"auto": "Automatic", "points": "Points", "lines": "Lines", "both": "Lines and points"}
_INTERVAL_DAYS = {"daily": 1, "8-day": 8, "monthly": 30.44, "annual": 365.25}


def _plot_dimensions(data: pd.DataFrame, *, runner: bool = False) -> dict[str, str]:
    titles = _RUNNER_DIMENSIONS if runner else _DIMENSIONS
    dimensions = {name: title for name, title in titles.items()
                  if ("variable" if name == "column" else name) in data}
    if runner:
        if "site" in data:
            dimensions["site"] = _DIMENSIONS["site"]
        dimensions.update({column: column.removeprefix("param:") for column in data if column.startswith("param:")})
    return dimensions


def _resolve_dimension(name: str, option: str, available: pd.Index, dimensions: Mapping[str, str]) -> str:
    if not isinstance(name, str):
        raise ValueError(f"{option} must specify a dimension name")
    if name == "variable":
        name = "column"
    if name not in dimensions:
        matches = [dimension for dimension in dimensions if name and dimension.startswith(name)]
        if len(matches) != 1:
            raise ValueError(f"Invalid {option} value {name!r}. Choose from: {', '.join(dimensions)}")
        name = matches[0]
    column = "variable" if name == "column" else name
    if column not in available:
        raise ValueError(f"{option} dimension {name!r} is not present in the selected outputs")
    return column


def _select_columns(data: pd.DataFrame, columns: str | Sequence[str] | None) -> list[str]:
    selected = [columns] if isinstance(columns, str) else list(columns or ())
    if selected:
        available = set(data["variable"])
        missing = dict.fromkeys(column for column in selected if column not in available)
        if missing:
            raise ValueError(f"The following columns are not present in the data: {', '.join(missing)}")
        return selected

    by_output = data.groupby("output", sort=False)["variable"].unique()
    shared = set.intersection(*(set(variables) for variables in by_output))
    if not shared:
        details = "; ".join(f"{output}: {', '.join(variables)}" for output, variables in by_output.items())
        raise ValueError(f"No columns are present in all outputs. Per-output columns: {details}")
    return [column for column in data["variable"].unique() if column in shared]


@dataclass
class _PreparedPlot:
    data: pd.DataFrame
    facets: list[str]
    colour: str
    common_yaxis: bool
    labels: PlotLabels
    colour_title: str
    observations: pd.DataFrame

    def observation_labels(self) -> dict[str, str]:
        if self.observations.empty:
            return {}
        labels = self.observations[["observation_id", "observation_label"]].drop_duplicates()
        shared = labels["observation_label"].duplicated(keep=False)
        return {source_id: f"{label} [{source_id}]" if repeated else label
                for (source_id, label), repeated in zip(labels.itertuples(index=False, name=None), shared)}


def _style_observations(plot: _PreparedPlot, style: str) -> pd.DataFrame:
    """Keep each site, binding, product and panel separate, including in an unfaceted plot."""
    if style not in _OBSERVATION_STYLES:
        raise ValueError(f"Invalid observation_style {style!r}. Choose from {', '.join(_OBSERVATION_STYLES)}")
    data = plot.observations
    if data.empty:
        return data
    keys = list(dict.fromkeys([*_MATCH_KEYS, *plot.facets, "observation_id"]))
    series = data.groupby(keys, sort=False, dropna=False, observed=True).ngroup()
    data = data.assign(_obs_series=series).sort_values(["_obs_series", "Date"])
    dates = data.groupby("_obs_series", sort=False)["Date"]
    interval = data["temporal_resolution"].map(_INTERVAL_DAYS)
    # Allow for calendar variation and the short MODIS interval at year end.
    elapsed = dates.diff() / pd.Timedelta(days=1)
    data["_obs_segment"] = (elapsed.isna() | elapsed.gt(1.5 * interval)).cumsum()
    if style == "auto":
        count = dates.transform("size")
        span = (dates.transform("last") - dates.transform("first")) / pd.Timedelta(days=1)
        lines = (count >= 3) & (count >= 0.75 * (1 + span / interval))
    else:
        lines = style in ("lines", "both")
    # A line cannot show an isolated reading, even in explicit line mode.
    data["_obs_line"] = lines & data["_obs_segment"].duplicated(keep=False)
    data["_obs_point"] = (style == "both") | ~data["_obs_line"]
    return data


def _prepare_plot(data: pd.DataFrame, columns: str | Sequence[str] | None, common_yaxis: bool,
                  facet_by: str | Sequence[str], colour_by: str,
                  metadata: Mapping[str, OutputMetadata] | None = None, *,
                  dimensions: Mapping[str, str] = _DIMENSIONS) -> _PreparedPlot:
    model = _model_rows(data)
    if model.empty:
        raise ValueError("No output data to plot")

    columns = _select_columns(model, columns)
    facet_names = [facet_by] if isinstance(facet_by, str) else facet_by
    facets = list(dict.fromkeys(
        _resolve_dimension(name, "facet_by", model.columns, dimensions) for name in facet_names
    ))
    colour = _resolve_dimension(colour_by, "colour_by", model.columns, dimensions)
    soil_labels = _soil_labels(model) if "layer" in (*facets, colour) else {}

    model = model[model["variable"].isin(columns)].copy()
    series = [column for column in _SERIES_COLUMNS if column in model]
    model["_plot_series"] = model.groupby(series, sort=False, dropna=False, observed=True).ngroup()
    model["_plot_colour"] = model[colour].astype("category")
    observations = pd.DataFrame()
    if "source_kind" in data and data["source_kind"].eq("observation").any():
        panel_keys = list(dict.fromkeys([*_MATCH_KEYS, *facets]))
        # A reference shared by differently coloured runs appears once, in neutral grey.
        panels = _gridcell_rows(model)[[*panel_keys, "_plot_colour"]].drop_duplicates()
        panels.loc[panels.duplicated(panel_keys, keep=False), "_plot_colour"] = None
        panels = panels.drop_duplicates(panel_keys)
        observed = data.loc[data["source_kind"].eq("observation"),
                            [*_MATCH_KEYS, "Date", "value", "observation_id", "observation_label",
                             "quantity", "temporal_resolution", "units"]]
        observations = observed.dropna(subset=["value"]).merge(panels, on=_MATCH_KEYS)
    colour_title = dimensions["column" if colour == "variable" else colour]
    return _PreparedPlot(model, facets, colour, common_yaxis, PlotLabels(model, facets, colour, soil_labels, metadata),
                         colour_title, observations)


def _static_plot(plot: _PreparedPlot, observation_style: str = "auto") -> ggplot:
    facet = facet_wrap(plot.facets, scales="fixed" if plot.common_yaxis else "free_y")
    facet.labeller = plot.labels
    colours = plot.data["_plot_colour"]
    figure = (
        ggplot(plot.data, aes(x="Date", y="value", colour="_plot_colour", group="_plot_series"))
        + geom_line()
        + facet
        + labs(x="Date", y="", colour=plot.colour_title)
        + scale_colour_discrete(breaks=True if colours.isna().any() else colours.cat.categories.tolist(),
                                labels=lambda breaks: plot.labels.legend(plot.colour, breaks))
        + theme_bw()
        + theme(legend_position="bottom", legend_box="vertical")
    )
    observations = _style_observations(plot, observation_style)
    if not observations.empty:
        labels = plot.observation_labels()
        lines = observations.loc[observations["_obs_line"]]
        points = observations.loc[observations["_obs_point"]]
        # Use the same limits so mixed point and line products share one legend.
        legend = {"name": "Observations", "labels": labels, "limits": list(labels)}
        if not lines.empty:
            dashes = ("dashed", "dotted", "dashdot")
            products = set(lines["observation_id"])
            types = {key: dashes[i % len(dashes)] if key in products else "" for i, key in enumerate(labels)}
            figure += geom_line(aes(group="_obs_segment", linetype="observation_id"),
                                data=lines, size=1.15, show_legend={"color": False})
            figure += scale_linetype_manual(values=types, **legend)
        if not points.empty:
            shapes = ("o", "s", "D", "^", "v")
            products = set(points["observation_id"])
            symbols = {key: shapes[i % len(shapes)] if key in products else "" for i, key in enumerate(labels)}
            figure += geom_point(aes(group="_obs_series", shape="observation_id"), data=points,
                                 fill="white", size=2.3, stroke=0.9, show_legend={"color": False})
            figure += scale_shape_manual(values=symbols, **legend)
    return figure


def plot_dave(
    repos: RepoPath | Sequence[RepoPath],
    outputs: str | Sequence[str],
    sites: str | Sequence[str],
    columns: str | Sequence[str] | None = None,
    common_yaxis: bool | None = None,
    facet_by: str | Sequence[str] = ("site", "output"),
    colour_by: str = "column",
    *,
    metadata: Mapping[str, OutputMetadata] | None = None,
    stale_threshold_secs: float = _STALE_THRESHOLD,
    missing: str = "error",
    observations: ObservationRegistry | None = None,
    observation_style: str = "auto",
) -> ggplot:
    """Plot OzFlux output time series from one or more DAVE repositories.

    By default, plot columns shared by every output and use a common y-axis
    only when multiple outputs are requested. Use `facet_by=()` for one panel.
    Pass `metadata` to add or override labels and units for this plot and
    `observations` to plot matching gridcell measurements.
    Set `observation_style` to "points", "lines" or "both" to override "auto",
    which draws lines for dense, regular measurements and points otherwise.
    Set `missing` to "warn" or "ignore" to plot only available files.
    """
    data = read_dave(repos, outputs, sites, stale_threshold_secs=stale_threshold_secs,
                     missing=missing, observations=observations, metadata=metadata)
    if common_yaxis is None:
        common_yaxis = not isinstance(outputs, str) and len(outputs) > 1
    plot = _prepare_plot(data, columns, common_yaxis, facet_by, colour_by, metadata)
    return _static_plot(plot, observation_style)
