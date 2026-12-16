"""Read, inspect, and plot outputs indexed by LPJ-GUESS Runner."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from warnings import warn

import pandas as pd
from plotnine import ggplot

from ._explorer import column_sets
from ._inventory import OutputFile, scan_outputs
from ._runner_catalog import RunnerSource, _basename, _catalog, _Catalog, _local_path, _Run, list_runner_jobs
from .metadata import OutputMetadata
from .observations import ObservationRegistry, _append_observations, _model_rows
from .plot import _plot_dimensions, _prepare_plot, _static_plot
from .read import RepoPath, _long_output, _STALE_THRESHOLD, _stem

_RUNNER_FACETS = ("instruction_file", "output", "column")
_RUNNER_COLOUR = "simulation"
_FILE_KEYS = ("run_id", "output_path")
_INS_OUTPUT = re.compile(r'^\s*(outputdirectory|file_[a-zA-Z0-9_]+)\s+"([^"]+)"')

ParameterValue = str | int | float | bool | None
ParameterFilters = Mapping[str, ParameterValue | Sequence[ParameterValue]]
__all__ = ["list_runner_jobs", "plot_runner", "read_runner", "runner_parameters"]


def _check_threshold(value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value >= 0:
        raise ValueError("stale_threshold_secs must be non-negative (or float('inf') to disable freshness filtering)")


def _names(values: str | Sequence[str], name: str) -> tuple[str, ...]:
    try:
        names = (values,) if isinstance(values, str) else tuple(values)
    except TypeError as exc:
        raise ValueError(f"{name} must contain non-empty strings") from exc
    if not all(isinstance(value, str) and value.strip() for value in names):
        raise ValueError(f"{name} must contain non-empty strings")
    return names


def _check_choices(values: Sequence[str], available: Sequence[str], name: str) -> None:
    unknown = tuple(dict.fromkeys(value for value in values if value not in available))
    if unknown:
        raise ValueError(f"Unknown {name}: {', '.join(unknown)}. Available: {', '.join(available)}")


def _select_runs(catalog: _Catalog, simulations: str | Sequence[str] | None = None,
                 instruction_files: str | Sequence[str] | None = None,
                 parameters: ParameterFilters | None = None) -> _Catalog:
    runs = catalog.runs
    if simulations is not None:
        selected = _names(simulations, "simulations")
        _check_choices(selected, tuple(dict.fromkeys(run.simulation for run in runs)), "simulations")
        runs = tuple(run for run in runs if run.simulation in selected)
    if instruction_files is not None:
        selected = _names(instruction_files, "instruction_files")
        available = tuple(dict.fromkeys(value for run in catalog.runs for value in (run.instruction_file, run.base_ins)))
        _check_choices(selected, available, "instruction_files")
        runs = tuple(run for run in runs if run.instruction_file in selected or run.base_ins in selected)
    if parameters is not None:
        if not isinstance(parameters, Mapping):
            raise ValueError("parameters must be a mapping of scoped parameter names to allowed values")
        _check_choices(_names(tuple(parameters), "parameters"), catalog.parameters, "parameters")
        allowed = {}
        for name, values in parameters.items():
            if isinstance(values, str) or not isinstance(values, Sequence):
                values = (values,)
            allowed[name] = {None if pd.isna(value) else str(value) for value in values}

        def matches(run: _Run) -> bool:
            values = run.parameter_values()
            return all(values.get(name) in choices for name, choices in allowed.items())

        runs = tuple(run for run in runs if matches(run))
    return _Catalog(runs, catalog.parameters)


def _parameter_table(catalog: _Catalog) -> pd.DataFrame:
    rows = [
        (run.run_id, run.simulation, run.instruction_file, item.parameter,
         "block" if item.block_type is not None else "top_level", item.block_type,
         item.block_name, item.name, item.value)
        for run in catalog.runs
        for item in run.factors
    ]
    return pd.DataFrame(rows, columns=[
        "run_id", "simulation", "instruction_file", "parameter", "type", "block_type", "block_name", "name", "value"
    ])


def runner_parameters(source: RunnerSource) -> pd.DataFrame:
    """Return one row per job and parameter override, preserving values as strings."""
    return _parameter_table(_catalog(source))


@lru_cache(maxsize=512)
def _instruction_outputs(ins_file: Path, mtime_ns: int, size: int) -> tuple[Path, dict[str, str]]:
    # Cache by file metadata so refreshing many jobs doesn't keep rereading their instructions.
    directory = ins_file.parent
    mappings = {}
    output_dir = None
    with ins_file.open(encoding="utf-8-sig") as stream:
        for line in stream:
            match = _INS_OUTPUT.match(line)
            if match is None:
                continue
            name, value = match.groups()
            if name == "outputdirectory":
                if output_dir is None:
                    output_dir = (directory / _local_path(value)).resolve()
            else:
                mappings.setdefault(_basename(value), name)
    return output_dir or directory, mappings


@dataclass(frozen=True)
class _RunnerFile:
    run: _Run
    file: OutputFile
    output_type: str | None

    @property
    def output(self) -> str:
        return _stem(self.output_type or self.file.output)


def _inventory(catalog: _Catalog, threshold: float) -> tuple[_RunnerFile, ...]:
    files = []
    for run in catalog.runs:
        try:
            stat = run.ins_file.stat()
            directory, mappings = _instruction_outputs(run.ins_file, stat.st_mtime_ns, stat.st_size)
        except FileNotFoundError:
            directory, mappings = run.ins_file.parent, {}
        files.extend(_RunnerFile(run, file, mappings.get(file.path.name))
                     for file in scan_outputs(directory, threshold))
    return tuple(files)


def _common_outputs(files: Sequence[_RunnerFile], catalog: _Catalog) -> tuple[str, ...]:
    if not catalog.runs:
        return ()
    available = defaultdict(set)
    for entry in files:
        if entry.file.status == "Available":
            available[entry.run.run_id].add(entry.output)
    return tuple(sorted(set.intersection(*(available[run.run_id] for run in catalog.runs))))


def _output_names(outputs: RepoPath | Sequence[RepoPath]) -> tuple[str, ...]:
    if isinstance(outputs, (str, Path)):
        outputs = (outputs,)
    selected = _names(tuple(str(item) if isinstance(item, Path) else item for item in outputs), "outputs")
    if not selected:
        raise ValueError("outputs must contain at least one output")
    return selected


def _select_files(files: Sequence[_RunnerFile], catalog: _Catalog, outputs: Sequence[str],
                  missing: str = "error") -> tuple[_RunnerFile, ...]:
    by_run = defaultdict(list)
    for entry in files:
        by_run[entry.run.run_id].append(entry)
    problems, selected = [], []
    for run in catalog.runs:
        for output in outputs:
            path = _local_path(output)
            stem = _stem(path.name)
            if path.is_absolute():
                absolute = path.resolve()
                matches = [entry for entry in by_run[run.run_id] if entry.file.path.resolve() == absolute]
            else:
                matches = [entry for entry in by_run[run.run_id]
                           if stem in (entry.output, _stem(entry.file.output))]
            if len(matches) > 1:
                raise ValueError(f"Output {output!r} matches multiple files for {run.run_id}. Select a full path.")
            status = matches[0].file.status if matches else "Missing"
            if status == "Available":
                selected.append(matches[0])
            else:
                problems.append(f"{run.instruction_file}/{run.simulation}: {output} ({status})")
    if problems and missing != "ignore":
        message = "Unavailable runner outputs:\n  " + "\n  ".join(problems)
        if missing == "error":
            raise ValueError(message)
        warn(message, UserWarning, stacklevel=3)
    if not selected:
        raise ValueError("No readable, non-empty, fresh runner outputs selected.")
    return tuple(dict.fromkeys(selected))


def _read_files(files: Sequence[_RunnerFile], parameters: Sequence[str], *,
                observations: ObservationRegistry | None = None,
                site_map: Mapping[str, str] | None = None,
                metadata: Mapping[str, OutputMetadata] | None = None) -> pd.DataFrame:
    tables = []
    for entry in files:
        path, run = entry.file.path, entry.run
        try:
            raw = pd.read_table(path, sep=r"\s+")
        except pd.errors.EmptyDataError:
            raise ValueError(f"Selected output file contains no data rows: {path}") from None
        if raw.empty:
            raise ValueError(f"Selected output file contains no data rows: {path}")
        data = _long_output(raw)
        if data.empty:
            raise ValueError(f"Selected output file contains no measurement columns: {path}")
        values = run.parameter_values()
        columns = {f"param:{parameter}": values.get(parameter) for parameter in parameters}
        tables.append(data.assign(
            run_id=run.run_id, simulation=run.simulation, instruction_file=run.instruction_file,
            base_ins=run.base_ins, ins_file=str(run.ins_file), simulation_key=run.key,
            output=entry.output, output_file=path.name, output_path=str(path), **columns,
        ))
    result = pd.concat(tables, ignore_index=True)
    if observations is None:
        return result
    if not isinstance(site_map, Mapping):
        raise ValueError("Runner observations require site_map mapping instruction file names to site names")
    _names(tuple(site_map), "site_map keys")
    _names(tuple(site_map.values()), "site_map values")
    result["site"] = result["instruction_file"].map(dict(site_map))
    if {"Lon", "Lat"} <= set(result):
        cells = result.loc[result["site"].notna(), ["run_id", "instruction_file", "Lon", "Lat"]]
        cells = cells.dropna(subset=["Lon", "Lat"]).drop_duplicates()
        multiple = cells.loc[cells["run_id"].duplicated(keep=False), "instruction_file"].unique()
        if len(multiple):
            raise ValueError(f"site_map requires single-gridcell runner jobs: {', '.join(multiple)}")
    return _append_observations(result, observations, metadata)


def read_runner(
    source: RunnerSource,
    outputs: RepoPath | Sequence[RepoPath],
    simulations: str | Sequence[str] | None = None,
    instruction_files: str | Sequence[str] | None = None,
    parameters: ParameterFilters | None = None,
    *,
    stale_threshold_secs: float = _STALE_THRESHOLD,
    missing: str = "error",
    observations: ObservationRegistry | None = None,
    site_map: Mapping[str, str] | None = None,
    metadata: Mapping[str, OutputMetadata] | None = None,
) -> pd.DataFrame:
    """Read long-form measurements and job metadata from completed runner jobs.

    Output IDs, filenames, stems and full paths are accepted. Use a scoped
    parameter name such as `pft:MRS:sla` to filter overrides. Use `None` to
    select jobs without that override. Freshness is assessed within each job.
    Set `missing` to "warn" or "ignore" to read only available files.
    When supplying `observations`, use `site_map` to map single-gridcell
    instruction file names to observation site names.
    """
    _check_threshold(stale_threshold_secs)
    if missing not in ("error", "warn", "ignore"):
        raise ValueError("missing must be 'error', 'warn', or 'ignore'")
    outputs = _output_names(outputs)
    catalog = _select_runs(_catalog(source), simulations, instruction_files, parameters)
    if not catalog.runs:
        raise ValueError("No runner simulations selected.")
    selected = _select_files(_inventory(catalog, stale_threshold_secs), catalog, outputs, missing)
    return _read_files(selected, catalog.parameters, observations=observations, site_map=site_map, metadata=metadata)


def plot_runner(
    source: RunnerSource,
    outputs: RepoPath | Sequence[RepoPath],
    simulations: str | Sequence[str] | None = None,
    instruction_files: str | Sequence[str] | None = None,
    parameters: ParameterFilters | None = None,
    columns: str | Sequence[str] | None = None,
    common_yaxis: bool | None = None,
    facet_by: str | Sequence[str] = _RUNNER_FACETS,
    colour_by: str = _RUNNER_COLOUR,
    *,
    stale_threshold_secs: float = _STALE_THRESHOLD,
    missing: str = "error",
    metadata: Mapping[str, OutputMetadata] | None = None,
    observations: ObservationRegistry | None = None,
    site_map: Mapping[str, str] | None = None,
    observation_style: str = "auto",
) -> ggplot:
    """Compare runner time series, optionally faceting or colouring by parameter overrides.

    Use `observation_style` to choose "auto", "points", "lines" or "both" as in `plot_dave`.
    """
    selected = _output_names(outputs)
    data = read_runner(source, selected, simulations, instruction_files, parameters,
                       stale_threshold_secs=stale_threshold_secs, missing=missing, metadata=metadata,
                       observations=observations, site_map=site_map)
    if columns is None or (not isinstance(columns, str) and not len(columns)):
        columns, _ = column_sets(_model_rows(data), _FILE_KEYS)
        if not columns:
            raise ValueError("No data columns are shared by every selected runner output. Provide columns explicitly.")
    shared_scale = len(selected) > 1 if common_yaxis is None else common_yaxis
    plot = _prepare_plot(data, columns, shared_scale, facet_by, colour_by, metadata,
                         dimensions=_plot_dimensions(data, runner=True))
    return _static_plot(plot, observation_style)
