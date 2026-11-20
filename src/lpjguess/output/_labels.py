"""Build facet and legend labels for output plots."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING
from warnings import warn

import pandas as pd
from plotnine import labeller

from .metadata import OutputMetadata, _output_id, _soil_layer_number, get_output_metadata

if TYPE_CHECKING:
    from plotnine.iapi import strip_label_details


_DIMENSION_TITLES = {"layer": "Layer", "patch": "Patch", "stand": "Stand", "indiv": "Individual"}
_SOIL_OUTPUTS = {"dave_soil_state", "dave_soil_properties"}


def _with_units(name: str, units: str) -> str:
    return f"{name} ({units})" if units and units != "-" else name


def _unambiguous(labels: dict[str, str]) -> dict[str, str]:
    counts = Counter(labels.values())
    return {
        key: f"{label} [{key}]" if counts[label] > 1 else label
        for key, label in labels.items()
    }


def _shared(values: set[str], fallback: str = "") -> str:
    return next(iter(values)) if len(values) == 1 else fallback


def _warn_if(items: list[str], message: str, fallback: str) -> None:
    if items:
        warn(f"{message}: {', '.join(items)}; {fallback}", stacklevel=4)


def _metadata_labels(data: pd.DataFrame, facets: list[str], colour: str,
                     overrides: Mapping[str, OutputMetadata] | None) -> tuple[
                         dict[str, dict[str, str]], dict[str, str], dict[tuple[str, str], str]
                     ]:
    custom = {_output_id(key): value for key, value in (overrides or {}).items()}
    outputs = data["output"].unique()
    metadata = {
        output: custom.get(_output_id(output)) or get_output_metadata(output)
        for output in outputs
    }
    _warn_if([output for output, entry in metadata.items() if entry is None],
             "No metadata found for outputs", "using raw names")

    names_by_output = {}
    units_by_output = defaultdict(set)
    names_by_column = defaultdict(set)
    units_by_column = defaultdict(set)
    labels_by_output = defaultdict(dict)
    for output, column in data[["output", "variable"]].drop_duplicates().itertuples(index=False, name=None):
        entry = metadata[output]
        name = entry.label_for(column) if entry else column
        units = entry.units_for(column) if entry else ""
        names_by_output[output] = (entry.name if entry else "") or output
        units_by_output[output].add(units)
        names_by_column[column].add(name)
        units_by_column[column].add(units)
        labels_by_output[output][column] = _with_units(name, units)

    if colour == "output" or ("output" in facets and "variable" not in facets):
        _warn_if([output for output, units in units_by_output.items() if len(units) > 1],
                 "Multiple units for plotted columns in outputs", "omitting units from output labels")
    if colour == "variable" or ("variable" in facets and "output" not in facets):
        _warn_if([column for column, names in names_by_column.items() if len(names) > 1],
                 "Conflicting column names across outputs for", "using raw column names")
        _warn_if([column for column, units in units_by_column.items() if len(units) > 1],
                 "Multiple units across outputs for columns", "omitting units from column labels")

    maps = {
        "output": _unambiguous({
            output: _with_units(name, _shared(units_by_output[output]))
            for output, name in names_by_output.items()
        }),
        "variable": _unambiguous({
            column: _with_units(_shared(names, column), _shared(units_by_column[column]))
            for column, names in names_by_column.items()
        }),
    }
    pairs = {
        (output, column): label
        for output, labels in labels_by_output.items()
        for column, label in _unambiguous(labels).items()
    }
    return maps, _unambiguous(names_by_output), pairs


def _dimension_value(value: str) -> str:
    # Concatenating outputs with missing dimensions can promote integer IDs to floats.
    integer, point, fraction = value.partition(".")
    if point and fraction == "0" and integer.lstrip("-").isdecimal():
        return integer
    return value


def _soil_labels(data: pd.DataFrame) -> dict[str, str]:
    if "layer" not in data or not set(data["output"]).issubset(_SOIL_OUTPUTS):
        return {}

    labels = {}
    inconsistent = []
    for layer, rows in data.groupby("layer", sort=False, observed=True):
        key = str(layer)
        value = _dimension_value(key) if not isinstance(layer, str) else key
        number = _soil_layer_number(value)
        labels[key] = f"Layer {number if number is not None else value}"
        bounds = []
        state = rows[rows["output"] == "dave_soil_state"]
        if {"depth_top", "depth_bottom"} <= set(state.columns):
            depths = state[["depth_top", "depth_bottom"]].apply(pd.to_numeric, errors="coerce")
            bounds.extend(depths.drop_duplicates().itertuples(index=False, name=None))

        properties = rows[rows["output"] == "dave_soil_properties"]
        geometry = properties[properties["variable"].isin(["thickness", "depth_bot"])]
        if not geometry.empty:
            thickness = pd.to_numeric(
                geometry.loc[geometry["variable"] == "thickness", "value"], errors="coerce"
            ).unique()
            bottom = pd.to_numeric(
                geometry.loc[geometry["variable"] == "depth_bot", "value"], errors="coerce"
            ).unique()
            if len(thickness) == len(bottom) == 1:
                bounds.append((bottom[0] - thickness[0], bottom[0]))
            else:
                bounds.append((float("nan"), float("nan")))

        if bounds:
            top, bottom = bounds[0]
            if (isfinite(top) and isfinite(bottom) and 0 <= top < bottom
                    and all(pair == (top, bottom) for pair in bounds)):
                if number is not None:
                    labels[key] += f" ({top / 10:g}-{bottom / 10:g} cm)"
            else:
                inconsistent.append(value)

    _warn_if(inconsistent, "Soil layer depths vary or are unavailable for layers", "showing layer numbers")
    return labels


class PlotLabels(labeller):
    def __init__(self, data: pd.DataFrame, facets: list[str], colour: str,
                 soil_labels: dict[str, str],
                 metadata: Mapping[str, OutputMetadata] | None):
        super().__init__()
        self.maps, self.output_names, self.pair_labels = _metadata_labels(data, facets, colour, metadata)
        self.maps["layer"] = soil_labels
        if "repo" in facets or colour == "repo":
            repos = data["repo"].unique()
            basenames = {repo: Path(repo).name for repo in repos}
            if len(repos) > 1 and len(set(basenames.values())) == len(repos):
                self.maps["repo"] = basenames

    def label(self, dimension: str, value: str | None) -> str:
        if value is None:
            return "Not overridden" if dimension.startswith("param:") else "NA"
        if value in ("nan", "<NA>", "None"):
            return "Not overridden" if dimension.startswith("param:") else value
        values = self.maps.get(dimension, {})
        if value in values:
            return values[value]
        title = _DIMENSION_TITLES.get(dimension)
        return f"{title} {_dimension_value(value)}" if title else value

    def legend(self, dimension: str, breaks: Iterable[object]) -> list[str]:
        return [self.label(dimension, str(value)) for value in breaks]

    def facet_values(self, variables: Mapping[str, str]) -> dict[str, str]:
        output = variables.get("output")
        column = variables.get("variable")
        labels = {dimension: self.label(dimension, value) for dimension, value in variables.items()}
        if output is not None and column is not None:
            labels["output"] = self.output_names.get(output, labels["output"])
            labels["variable"] = self.pair_labels.get((output, column), labels["variable"])
        return labels

    def __call__(self, label_info: strip_label_details) -> strip_label_details:
        result = label_info.copy()
        result.variables.update(self.facet_values(result.variables))
        return result
