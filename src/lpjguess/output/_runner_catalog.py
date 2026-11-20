"""Read the runner's on-disk catalog without loading the runner package."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Protocol

import pandas as pd

from .read import RepoPath

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


class _HasOutputDirectory(Protocol):
    @property
    def output_directory(self) -> RepoPath: ...


RunnerSource = RepoPath | pd.DataFrame | Mapping[str, RepoPath] | _HasOutputDirectory
_PARAMETER_NAMES = "runner_parameter_names"
_JOB_COLUMNS = ("run_id", "simulation", "instruction_file", "path", "base_ins", "ins_file",
                "key", "pfts", "factors", "generated_at_utc")


def _local_path(value: str) -> Path:
    return Path(value.replace("\\", "/"))


def _basename(value: str) -> str:
    return PurePosixPath(value.replace("\\", "/")).name


def _source_directory(source: RunnerSource) -> Path:
    value = source
    if isinstance(source, Mapping):
        value = source.get("output_directory")
    elif not isinstance(source, (str, Path)):
        value = getattr(source, "output_directory", None)
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("Expected a runner output directory, an object with output_directory, or a job table")
    return Path(value).expanduser().resolve()


def _read_toml(path: Path, description: str) -> dict:
    try:
        with path.open("rb") as stream:
            return tomllib.load(stream)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Cannot find {description}: {path}") from exc
    except (ValueError, OSError) as exc:
        raise ValueError(f"Cannot read {description} {path}: {exc}") from exc


def _required_text(fields: Mapping, key: str, source: str) -> str:
    value = fields.get(key)
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{source} must specify a non-empty {key!r}")
    return str(value)


def _instruction_label(base_ins: str) -> str:
    return re.sub(r"\s+", "_", Path(_basename(base_ins)).stem.strip())


@dataclass(frozen=True)
class _Override:
    name: str
    value: str
    block_type: str | None = None
    block_name: str | None = None

    @property
    def parameter(self) -> str:
        if self.block_type is not None:
            return f"{self.block_type}:{self.block_name}:{self.name}"
        return self.name


def _overrides(factors, source: str) -> tuple[_Override, ...]:
    if not isinstance(factors, (list, tuple)):
        raise ValueError(f"{source} must specify factors as a list of tables")
    overrides: dict[str, _Override] = {}
    for factor in factors:
        if not isinstance(factor, Mapping):
            raise ValueError(f"{source} contains an invalid factor")
        name, value = factor.get("name"), factor.get("value")
        if not name or value is None or factor.get("type") == "dummy":
            continue
        block_type, block_name = factor.get("block_type"), factor.get("block_name")
        if block_type is None or block_name is None:
            block_type, block_name = None, None
        item = _Override(str(name), str(value), block_type, block_name)
        overrides.pop(item.parameter, None)
        overrides[item.parameter] = item
    return tuple(overrides.values())


@dataclass(frozen=True)
class _Run:
    path: Path
    simulation: str
    instruction_file: str
    base_ins: str
    ins_file: Path
    key: str
    factors: tuple[_Override, ...]
    pfts: tuple[str, ...]
    generated_at_utc: str | None

    @property
    def run_id(self) -> str:
        return str(self.path)

    def parameter_values(self) -> dict[str, str]:
        return {factor.parameter: factor.value for factor in self.factors}


@dataclass(frozen=True)
class _Catalog:
    runs: tuple[_Run, ...]
    parameters: tuple[str, ...]

    def table(self) -> pd.DataFrame:
        rows = [
            (run.run_id, run.simulation, run.instruction_file, str(run.path), run.base_ins,
             str(run.ins_file), run.key, run.pfts, tuple(asdict(item) for item in run.factors),
             run.generated_at_utc)
            for run in self.runs
        ]
        table = pd.DataFrame(rows, columns=list(_JOB_COLUMNS))
        table.attrs[_PARAMETER_NAMES] = self.parameters
        return table


def _run(fields: Mapping, path: Path, simulation_key: str, source: str) -> _Run:
    base_ins = _required_text(fields, "base_ins", source)
    ins_file = _local_path(_required_text(fields, "ins_file", source))
    generated = fields.get("generated_at_utc")
    if isinstance(generated, datetime):
        generated = generated.replace(tzinfo=generated.tzinfo or timezone.utc).astimezone(timezone.utc).isoformat()
    pfts = fields.get("pfts", ())
    if not isinstance(pfts, (tuple, list)) or not all(isinstance(pft, str) for pft in pfts):
        raise ValueError(f"{source} must specify pfts as a list of strings")
    return _Run(
        path, _required_text(fields, simulation_key, source),
        fields["instruction_file"] if "instruction_file" in fields else _instruction_label(base_ins),
        base_ins, (path / ins_file).resolve(), _required_text(fields, "key", source),
        _overrides(fields.get("factors", ()), source), tuple(pfts),
        generated if isinstance(generated, str) else None,
    )


def _read_directory(directory: Path) -> list[_Run]:
    index_path = directory / "index.toml"
    entries = _read_toml(index_path, "simulation index").get("simulations")
    if not isinstance(entries, list) or not all(isinstance(entry, str) and entry.strip() for entry in entries):
        raise ValueError(f"{index_path} must specify simulations as a list of relative directory paths")
    runs = []
    for entry in entries:
        relative = _local_path(entry)
        path = (directory / relative).resolve()
        if relative.is_absolute() or PureWindowsPath(entry).drive or not path.is_relative_to(directory):
            raise ValueError(f"Simulation directory {entry!r} must be relative to {index_path.parent}")
        manifest = path / "manifest.toml"
        runs.append(_run(_read_toml(manifest, "simulation manifest"), path, "name", str(manifest)))
    return runs


def _catalog(source: RunnerSource) -> _Catalog:
    known: Sequence[str] = ()
    if isinstance(source, pd.DataFrame):
        required = {"simulation", "instruction_file", "path", "base_ins", "ins_file", "key", "factors"}
        if not required <= set(source):
            raise ValueError(f"Runner job table is missing columns: {', '.join(sorted(required - set(source)))}")
        known = source.attrs.get(_PARAMETER_NAMES, ())
        rows = []
        for i, fields in enumerate(source.to_dict("records"), start=1):
            label = f"Runner job table row {i}"
            _required_text(fields, "instruction_file", label)
            path = Path(_required_text(fields, "path", label)).expanduser().resolve()
            rows.append(_run(fields, path, "simulation", label))
    else:
        rows = _read_directory(_source_directory(source))
    unique = {}
    for run in rows:
        unique.setdefault(run.run_id, run)
    instructions = defaultdict(set)
    for run in unique.values():
        instructions[run.instruction_file].add(run.base_ins)
    runs = tuple(
        replace(run, instruction_file=f"{run.instruction_file} [{run.base_ins}]")
        if len(instructions[run.instruction_file]) > 1 else run
        for run in unique.values()
    )
    parameters = tuple(dict.fromkeys([*known, *(factor.parameter for run in runs for factor in run.factors)]))
    return _Catalog(runs, parameters)


def list_runner_jobs(source: RunnerSource) -> pd.DataFrame:
    """List indexed runner jobs and their manifest metadata.

    Pass a runner output directory or an object exposing `output_directory`.
    The resulting table can be filtered with pandas and passed to the runner
    reader, plotter, or explorer.
    """
    return _catalog(source).table()
