"""Built-in and custom output metadata for display in plots."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from functools import cache
from importlib.resources import files
import json
from pathlib import Path
import re
from types import MappingProxyType

_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


@dataclass(frozen=True)
class OutputMetadata:
    """Describe an output and optionally override names and units by column."""

    name: str
    description: str = ""
    units: str = ""
    aggregation_level: str = ""
    temporal_resolution: str = ""
    column_units: Mapping[str, str] = field(default_factory=dict)
    column_labeller: Callable[[str], str] | None = None

    def label_for(self, column: str) -> str:
        if column == "monthly" and self.temporal_resolution == "monthly" and self.name:
            return self.name
        return self.column_labeller(column) if self.column_labeller else column

    def units_for(self, column: str) -> str:
        return self.column_units.get(column, self.units)


def _output_id(output: str | Path) -> str:
    stem = Path(output).name.removesuffix(".out").removeprefix("file_")
    return f"file_{stem}"


def _soil_layer_number(value: str) -> int | None:
    return int(value) + 1 if re.fullmatch(r"0|[1-9][0-9]*", value) else None


def _soil_psi_label(column: str) -> str:
    layer = column.removeprefix("soil_psi")
    number = _soil_layer_number(layer)
    return f"Layer {number if number is not None else layer}"


@cache
def _builtin_metadata() -> dict[str, OutputMetadata]:
    labellers = {"soil_psi_layer": _soil_psi_label}
    source = files("lpjguess.output").joinpath("output_metadata.json")
    entries = {}
    for row in json.loads(source.read_text(encoding="utf-8")):
        output_id = row.pop("id")
        labeller = row.pop("column_labeller", None)
        row["column_units"] = MappingProxyType(row.get("column_units", {}))
        entries[output_id] = OutputMetadata(
            **row, column_labeller=labellers[labeller] if labeller else None
        )
    return entries


def get_output_metadata(output: str | Path) -> OutputMetadata | None:
    """Look up built-in metadata by output stem, instruction ID or filename."""
    return _builtin_metadata().get(_output_id(output))


def _metadata_for(
    outputs: Iterable[str], overrides: Mapping[str, OutputMetadata] | None,
) -> dict[str, OutputMetadata | None]:
    custom = {_output_id(key): value for key, value in (overrides or {}).items()}
    return {output: custom.get(_output_id(output)) or get_output_metadata(output) for output in outputs}
