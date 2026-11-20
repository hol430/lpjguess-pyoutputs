from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd
from plotnine import aes, facet_wrap, geom_line, ggplot, labs, scale_colour_discrete, theme, theme_bw

from ._labels import PlotLabels, _soil_labels
from .metadata import OutputMetadata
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


def _plot_dimensions(data: pd.DataFrame, *, runner: bool = False) -> dict[str, str]:
    titles = _RUNNER_DIMENSIONS if runner else _DIMENSIONS
    dimensions = {name: title for name, title in titles.items()
                  if ("variable" if name == "column" else name) in data}
    if runner:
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


def _prepare_plot(data: pd.DataFrame, columns: str | Sequence[str] | None, common_yaxis: bool,
                  facet_by: str | Sequence[str], colour_by: str,
                  metadata: Mapping[str, OutputMetadata] | None = None, *,
                  dimensions: Mapping[str, str] = _DIMENSIONS) -> _PreparedPlot:
    if data.empty:
        raise ValueError("No output data to plot")

    columns = _select_columns(data, columns)
    facet_names = [facet_by] if isinstance(facet_by, str) else facet_by
    facets = list(dict.fromkeys(
        _resolve_dimension(name, "facet_by", data.columns, dimensions) for name in facet_names
    ))
    colour = _resolve_dimension(colour_by, "colour_by", data.columns, dimensions)
    soil_labels = _soil_labels(data) if "layer" in (*facets, colour) else {}

    data = data[data["variable"].isin(columns)].copy()
    series = [column for column in _SERIES_COLUMNS if column in data]
    data["_plot_series"] = data.groupby(series, sort=False, dropna=False, observed=True).ngroup()
    data["_plot_colour"] = data[colour].astype("category")
    colour_title = dimensions["column" if colour == "variable" else colour]
    return _PreparedPlot(data, facets, colour, common_yaxis, PlotLabels(data, facets, colour, soil_labels, metadata),
                         colour_title)


def _static_plot(plot: _PreparedPlot) -> ggplot:
    facet = facet_wrap(plot.facets, scales="fixed" if plot.common_yaxis else "free_y")
    facet.labeller = plot.labels
    return (
        ggplot(plot.data, aes(x="Date", y="value", colour="_plot_colour", group="_plot_series"))
        + geom_line()
        + facet
        + labs(x="Date", y="", colour=plot.colour_title)
        + scale_colour_discrete(labels=lambda breaks: plot.labels.legend(plot.colour, breaks))
        + theme_bw()
        + theme(legend_position="bottom")
    )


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
) -> ggplot:
    """Plot OzFlux output time series from one or more DAVE repositories.

    By default, plot columns shared by every output and use a common y-axis
    only when multiple outputs are requested. Use `facet_by=()` for one panel.
    Pass `metadata` to add or override labels and units for this plot.
    """
    data = read_dave(repos, outputs, sites, stale_threshold_secs=stale_threshold_secs)
    if common_yaxis is None:
        common_yaxis = not isinstance(outputs, str) and len(outputs) > 1
    return _static_plot(_prepare_plot(data, columns, common_yaxis, facet_by, colour_by, metadata))
