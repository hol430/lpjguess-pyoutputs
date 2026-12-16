"""Data selection and exports shared by the output explorers."""

from __future__ import annotations

from collections.abc import Callable, Collection, Hashable, Sequence
from dataclasses import dataclass
from io import BytesIO
from math import sqrt
from typing import Generic, TypeVar
from warnings import catch_warnings, simplefilter

import pandas as pd

from .metadata import _output_id, get_output_metadata
from .observations import ObservationRegistry, _gridcell_rows, _MATCH_KEYS
from .plot import _PreparedPlot, _static_plot

T = TypeVar("T")


@dataclass(frozen=True)
class Result(Generic[T]):
    value: T | None = None
    warnings: tuple[str, ...] = ()
    error: str | None = None


def capture(action: Callable[[], T]) -> Result[T]:
    value, error = None, None
    with catch_warnings(record=True) as caught:
        simplefilter("always")
        try:
            value = action()
        except Exception as exc:
            error = str(exc) or type(exc).__name__
    return Result(value, tuple(dict.fromkeys(str(item.message) for item in caught)), error)


class SelectedData:
    """Cache the last successful read within a single browser session."""

    def __init__(self) -> None:
        self._key: Hashable | None = None
        self._result: Result[pd.DataFrame] = Result()

    def read(self, key: Hashable, load: Callable[[], pd.DataFrame]) -> Result[pd.DataFrame]:
        if key == self._key:
            return self._result
        result = capture(load)
        if result.value is not None:
            self._key, self._result = key, result
        return result


def keep_selection(selected: Sequence[str], choices: Collection[str],
                   default: Sequence[str]) -> list[str]:
    return [value for value in selected if value in choices] or [value for value in default if value in choices]


def output_choices(outputs: Sequence[str], observations: ObservationRegistry | None = None) -> dict[str, dict[str, str]]:
    groups: dict[str, dict[str, str]] = {}
    bound_outputs = observations._bound_outputs() if observations is not None else set()
    for output in outputs:
        entry = get_output_metadata(output)
        if entry is None:
            group, label = "Other outputs", output
        else:
            group = entry.name.strip() or "Other outputs"
            label = f"{entry.temporal_resolution.title()} {entry.aggregation_level.title()}-level {entry.description} [{output}]"
        if _output_id(output) in bound_outputs:
            label += " (observations registered)"
        groups.setdefault(group, {})[output] = label
    return dict(sorted(groups.items()))


def column_sets(data: pd.DataFrame, file_keys: Sequence[str]) -> tuple[list[str], list[str]]:
    by_file = data.groupby(list(file_keys), sort=False, observed=True, dropna=False)["variable"].unique()
    common = set.intersection(*(set(columns) for columns in by_file)) if len(by_file) else set()
    variables = data["variable"].unique()
    return [column for column in variables if column in common], sorted(variables)


def _scores(model: pd.Series, observed: pd.Series) -> dict[str, int | float]:
    pairs = pd.DataFrame({"model": model.reindex(observed.index), "observed": observed})
    pairs = pairs.apply(pd.to_numeric, errors="coerce").astype(float)
    pairs = pairs.loc[pairs.abs().lt(float("inf")).all(axis=1)]

    model, observed = pairs["model"], pairs["observed"]
    mse = (model - observed).pow(2).mean()
    r2 = nse = float("nan")
    if observed.nunique() > 1:
        variance = observed.var(ddof=0)
        if variance > 0:
            nse = 1 - mse / variance
        if model.nunique() > 1:
            r2 = model.corr(observed) ** 2
    return {"Matched dates": len(pairs), "R²": r2, "RMSE": sqrt(mse), "NSE": nse}


def comparison_metrics(plot: _PreparedPlot) -> pd.DataFrame:
    """Compare each plotted gridcell series to each observation product on shared dates."""
    if plot.observations.empty:
        return pd.DataFrame()

    # The same observation can appear in multiple facets. Count each observation once per model series.
    measured = plot.observations[[*_MATCH_KEYS, "observation_id", "Date", "value"]].drop_duplicates()
    by_target = {key: rows.groupby("observation_id", sort=False, observed=True)
                 for key, rows in measured.groupby(_MATCH_KEYS, sort=False, observed=True)}
    labels = plot.observation_labels()
    titles = {
        "repo": "Source", "instruction_file": "Instruction file", "simulation": "Simulation", "run_id": "Run",
        "site": "Site", "Lon": "Longitude", "Lat": "Latitude", "output": "Output", "variable": "Column",
    }
    titles = {name: title for name, title in titles.items() if name in plot.data}

    comparisons = []
    for _, series in _gridcell_rows(plot.data).groupby("_plot_series", sort=False):
        first = series.iloc[0]
        products = by_target.get(tuple(first[key] for key in _MATCH_KEYS))
        if products is None:
            continue
        model = series.set_index("Date")["value"]
        model = model.loc[~model.index.duplicated(keep=False)]
        description = {title: first[name] for name, title in titles.items()}
        description["Column"] = plot.labels.pair_labels[first["output"], first["variable"]]
        for source, product in products:
            comparisons.append({**description, "Observation": labels[source],
                                **_scores(model, product.set_index("Date")["value"])})
    return pd.DataFrame(comparisons)


@dataclass(frozen=True)
class PlotOptions:
    columns: tuple[str, ...]
    common_yaxis: bool
    facets: tuple[str, ...]
    colour: str
    observation_style: str = "auto"


def plot_image(plot: _PreparedPlot, format: str, observation_style: str = "auto") -> bytes:
    with BytesIO() as buffer:
        _static_plot(plot, observation_style).save(buffer, format=format, width=12, height=8, dpi=150, verbose=False)
        return buffer.getvalue()
