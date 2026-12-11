"""Shiny explorer for catalogued runner jobs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from math import isinf
from pathlib import Path
from pprint import pformat
from typing import TYPE_CHECKING

import pandas as pd

from ._explorer import PlotOptions, Result, SelectedData, capture, column_sets, keep_selection, output_choices
from ._runner_catalog import RunnerSource, _catalog, _Catalog, _PARAMETER_NAMES, _source_directory
from .metadata import OutputMetadata
from .observations import ObservationRegistry, _model_rows
from .plot import _plot_dimensions, _RUNNER_DIMENSIONS
from .read import _nonnegative, _STALE_THRESHOLD
from .runner import (
    ParameterFilters, _check_threshold, _common_outputs, _FILE_KEYS, _inventory, _parameter_table,
    _read_files, _RUNNER_COLOUR, _RUNNER_FACETS, _RunnerFile, _select_files, _select_runs,
)

if TYPE_CHECKING:
    from shiny import App, Inputs, Outputs, Session

_EMPTY = _Catalog((), ())


def _parameter_id(parameter: str) -> str:
    return "parameter_" + parameter.encode().hex()


def _parameter_tokens(catalog: _Catalog, parameters: Sequence[str]) -> dict[str, dict[str, str | None]]:
    by_run = [run.parameter_values() for run in catalog.runs]
    choices = {}
    for parameter in parameters:
        values = {params.get(parameter) for params in by_run}
        tokens = {"value_" + value.encode().hex(): value for value in sorted(v for v in values if v is not None)}
        if None in values:
            tokens["unset"] = None
        choices[parameter] = tokens
    return choices


def _runner_plot_code(directory: Path | None, catalog: _Catalog, selected: _Catalog,
                      outputs: Sequence[str], options: PlotOptions, threshold: float,
                      common: Sequence[str], parameters: ParameterFilters, *,
                      site_map: Mapping[str, str] | None = None, uses_metadata: bool = False) -> str:
    if directory is not None:
        setup = "from lpjguess.output import plot_runner\n\n"
        source = repr(str(directory))
        job_filters = {
            "simulations": list(dict.fromkeys(run.simulation for run in selected.runs)),
            "instruction_files": list(dict.fromkeys(run.instruction_file for run in selected.runs)),
        }
        selected_ids = {run.run_id for run in selected.runs}
        for key in tuple(job_filters):
            candidate = {name: value for name, value in job_filters.items() if name != key}
            jobs = _select_runs(catalog, parameters=parameters, **candidate)
            if {run.run_id for run in jobs.runs} == selected_ids:
                del job_filters[key]
        filters: dict[str, object] = dict(job_filters)
        if parameters:
            filters["parameters"] = dict(parameters)
    else:
        runs = selected.table()
        rows = runs.astype(object).where(runs.notna(), None).to_dict("records")
        setup = ("import pandas as pd\nfrom lpjguess.output import plot_runner\n\n"
                 f"runs = pd.DataFrame({pformat(rows, sort_dicts=False)})\n"
                 f"runs.attrs[{_PARAMETER_NAMES!r}] = {selected.parameters!r}\n\n")
        source, filters = "runs", {}
    if set(options.columns) != set(common):
        filters["columns"] = list(options.columns)
    if options.common_yaxis != (len(outputs) > 1):
        filters["common_yaxis"] = options.common_yaxis
    if options.facets != _RUNNER_FACETS:
        filters["facet_by"] = list(options.facets)
    if options.colour != _RUNNER_COLOUR:
        filters["colour_by"] = options.colour
    if site_map is not None:
        setup += "# Use the ObservationRegistry passed to runner_shiny as `observations`.\n"
        filters["site_map"] = dict(site_map)
    if uses_metadata:
        setup += "# Use the output metadata passed to runner_shiny as `metadata`.\n"
    output_arg = outputs[0] if len(outputs) == 1 else list(outputs)
    if not filters and not uses_metadata and threshold == _STALE_THRESHOLD:
        return f"{setup}plot_runner({source}, {output_arg!r}).show()"
    arguments = "".join(f"\n    {name}={value!r}," for name, value in filters.items())
    if site_map is not None:
        arguments += "\n    observations=observations,"
    if uses_metadata:
        arguments += "\n    metadata=metadata,"
    if threshold != _STALE_THRESHOLD:
        value = "float('inf')" if isinf(threshold) else repr(threshold)
        arguments += f"\n    stale_threshold_secs={value},"
    return f"{setup}plot_runner(\n    {source},\n    {output_arg!r},{arguments}\n).show()"


@dataclass(frozen=True)
class _Snapshot:
    jobs: _Catalog = _EMPTY
    files: tuple[_RunnerFile, ...] = ()
    outputs: tuple[str, ...] = ()
    error: str | None = None

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                (entry.run.instruction_file, entry.run.simulation, entry.output, entry.file.path.name,
                 str(entry.file.path), entry.file.size,
                 datetime.fromtimestamp(entry.file.mtime_ns / 1e9), entry.file.status)
                for entry in self.files
            ],
            columns=["instruction_file", "simulation", "output", "file", "path", "size", "modified", "status"],
        )


def runner_shiny(
    source: RunnerSource | None = None,
    *,
    stale_threshold_secs: float = _STALE_THRESHOLD,
    refresh_interval: float = 5000,
    observations: ObservationRegistry | None = None,
    site_map: Mapping[str, str] | None = None,
    metadata: Mapping[str, OutputMetadata] | None = None,
) -> App:
    """Create a Shiny app for runner outputs.

    Pass an output directory, an object exposing that directory, or a job
    table from `list_runner_jobs()`. Leave it unset to open a directory from
    the app. Set `refresh_interval=0` to disable periodic filesystem checks.
    When supplying `observations`, use `site_map` to map instruction files to sites.
    """
    _check_threshold(stale_threshold_secs)
    _nonnegative(refresh_interval, "refresh_interval")
    if isinstance(source, pd.DataFrame):
        initial: Path | _Catalog | None = _catalog(source)
    elif source is not None:
        initial = _source_directory(source)
        _catalog(initial)
    else:
        initial = None

    from shiny import App, reactive, render, ui

    from ._shiny import explorer_tabs, file_grid, plot_controls, plot_server

    app_ui = ui.page_sidebar(
        ui.sidebar(
            ui.h4("Source"),
            ui.input_text("source_path", "Runner output directory", value=str(initial) if isinstance(initial, Path) else ""),
            ui.input_action_button("open_source", "Open directory"),
            ui.p("Choose a directory on this machine containing index.toml and completed simulations.",
                 class_="text-body-secondary"),
            ui.input_selectize("instruction_files", "Instruction files", [], multiple=True),
            ui.input_selectize("simulations", "Simulations", [], multiple=True),
            ui.input_selectize("filter_parameters", "Filter by parameters", [], multiple=True),
            ui.output_ui("parameter_filters"),
            ui.input_selectize("outputs", "Outputs shared by selected jobs", [], multiple=True),
            ui.input_action_button("refresh", "Refresh files"),
            ui.hr(),
            plot_controls(_RUNNER_FACETS, _RUNNER_COLOUR, _RUNNER_DIMENSIONS),
            width=345,
        ),
        ui.output_ui("availability"),
        ui.output_ui("messages"),
        explorer_tabs(
            ui.nav_panel("Jobs", ui.output_data_frame("jobs")),
            ui.nav_panel("Parameters", ui.output_data_frame("parameters")),
        ),
        title="Runner output explorer",
        fillable=False,
    )

    def server(input: Inputs, output: Outputs, session: Session):
        source = reactive.value(initial)
        catalog_result = reactive.value(Result(_EMPTY))
        snapshot = reactive.value(_Snapshot())
        shared_outputs = reactive.value(())
        cache = SelectedData()
        last_job_choices: dict[str, tuple[str, ...]] = {}

        @reactive.effect
        @reactive.event(input.open_source)
        def open_directory():
            path = input.source_path().strip()
            if not path:
                return
            directory = _source_directory(path)
            result = capture(lambda: _catalog(directory))
            if result.error:
                ui.notification_show(result.error, type="error", duration=None)
            else:
                source.set(directory)
                catalog_result.set(result)

        @reactive.calc
        def refresh():
            if refresh_interval:
                reactive.invalidate_later(refresh_interval / 1000)
            return input.refresh()

        @reactive.effect(priority=1)
        def refresh_catalog():
            refresh()
            current = source.get()
            result = capture(lambda: _catalog(current)) if isinstance(current, Path) else Result(current or _EMPTY)
            with reactive.isolate():
                if result != catalog_result.get():
                    catalog_result.set(result)

        @reactive.calc
        def catalog():
            return catalog_result.get().value or _EMPTY

        @reactive.effect
        def sync_job_controls():
            current = catalog()
            choices = {
                "instruction_files": tuple(dict.fromkeys(run.instruction_file for run in current.runs)),
                "simulations": tuple(dict.fromkeys(run.simulation for run in current.runs)),
                "filter_parameters": current.parameters,
            }
            with reactive.isolate():
                for name, values in choices.items():
                    if values == last_job_choices.get(name):
                        continue
                    selected = input[name]() or ()
                    if name == "filter_parameters":
                        selected = keep_selection(selected, values, ())
                    elif set(selected) == set(last_job_choices.get(name, ())):
                        selected = list(values)
                    else:
                        selected = keep_selection(selected, values, values)
                    ui.update_selectize(name, choices=list(values), selected=selected)
                    last_job_choices[name] = values

        @reactive.calc
        def parameter_choices():
            current = catalog()
            active = [name for name in (input.filter_parameters() or ()) if name in current.parameters]
            return _parameter_tokens(current, active)

        @render.ui
        def parameter_filters():
            controls = []
            for name, values in parameter_choices().items():
                identifier = _parameter_id(name)
                choices = {"all": "All values", **{
                    token: "Not overridden" if value is None else value for token, value in values.items()
                }}
                with reactive.isolate():
                    current = input[identifier]() if identifier in input else ()
                selected = keep_selection(current or (), choices, ("all",))
                controls.append(ui.input_selectize(identifier, f"{name} values", choices,
                                                   selected=selected, multiple=True))
            return ui.TagList(*controls)

        @reactive.calc
        def filters():
            chosen = {}
            for name, values in parameter_choices().items():
                identifier = _parameter_id(name)
                tokens = (input[identifier]() or ()) if identifier in input else ()
                if "all" not in tokens:
                    matched = [values[token] for token in tokens if token in values]
                    if matched:
                        chosen[name] = matched
            return chosen

        @reactive.calc
        def selected_jobs():
            current = catalog()
            instructions, simulations = input.instruction_files() or (), input.simulations() or ()
            if not instructions or not simulations:
                return _Catalog((), current.parameters)
            available_ins = {run.instruction_file for run in current.runs}
            available_sims = {run.simulation for run in current.runs}
            if not set(instructions) <= available_ins or not set(simulations) <= available_sims:
                return _Catalog((), current.parameters)
            return _select_runs(current, simulations, instructions, filters())

        @reactive.effect
        def refresh_files():
            refresh()
            jobs = selected_jobs()
            result = capture(lambda: _inventory(jobs, stale_threshold_secs))
            files = result.value or ()
            current = _Snapshot(jobs, files, _common_outputs(files, jobs), result.error)
            with reactive.isolate():
                if current != snapshot.get():
                    snapshot.set(current)
                if current.outputs != shared_outputs.get():
                    shared_outputs.set(current.outputs)

        @reactive.effect
        def sync_outputs():
            choices = shared_outputs.get()
            default = ("dave_lai",) if "dave_lai" in choices else choices[:1]
            with reactive.isolate():
                selected = keep_selection(input.outputs() or (), choices, default)
                ui.update_selectize("outputs", choices=output_choices(choices), selected=selected)

        @reactive.calc
        def selection():
            current = snapshot.get()
            outputs = tuple(input.outputs() or ())
            if current.jobs == selected_jobs() and outputs and set(outputs) <= set(current.outputs):
                return current, outputs
            return None

        @reactive.calc
        def load():
            chosen = selection()
            if chosen is None:
                return Result()
            current, outputs = chosen
            selection_result = capture(lambda: _select_files(current.files, current.jobs, outputs))
            if selection_result.value is None:
                return Result(error=selection_result.error)
            files = selection_result.value
            refresh_count = input.refresh() if observations is not None else None
            return cache.read((files, current.jobs.parameters, refresh_count), lambda: _read_files(
                files, current.jobs.parameters, observations=observations, site_map=site_map, metadata=metadata,
            ))

        @render.ui
        def availability():
            current = snapshot.get()
            result = catalog_result.get()
            if result.error or current.error:
                message = result.error or current.error
            elif not catalog().runs:
                message = "Open a directory containing runner simulations."
            elif not current.jobs.runs:
                message = "Select instruction files, simulations, and parameters matching at least one job."
            elif not current.outputs:
                message = "No fresh outputs are shared by the selected jobs. See Files for details."
            elif not selection():
                message = "Select one or more shared outputs."
            else:
                excluded = sum(entry.file.status != "Available" for entry in current.files)
                message = (f"{len(current.jobs.runs)} selected job(s), {len(current.outputs)} shared fresh output(s). "
                           f"{excluded} file(s) excluded.")
            return ui.p(message, role="status", class_="text-body-secondary")

        @render.data_frame
        def jobs():
            return render.DataGrid(selected_jobs().table()[["instruction_file", "simulation", "run_id"]])

        @render.data_frame
        def parameters():
            return render.DataGrid(_parameter_table(selected_jobs()))

        @render.data_frame
        def files():
            return file_grid(snapshot.get().table())

        def code_for(options: PlotOptions) -> str:
            chosen, data = selection(), load().value
            if chosen is None or data is None:
                return ""
            current, outputs = chosen
            directory = source.get()
            common, _ = column_sets(_model_rows(data), _FILE_KEYS)
            return _runner_plot_code(directory if isinstance(directory, Path) else None,
                                     catalog(), current.jobs, outputs, options, stale_threshold_secs, common, filters(),
                                     site_map=site_map if observations is not None else None,
                                     uses_metadata=metadata is not None)

        plot_server(input, load=load, file_keys=_FILE_KEYS, default_facets=lambda: _RUNNER_FACETS,
                    multiple_outputs=lambda: len(input.outputs() or ()) > 1, code_for=code_for,
                    file_prefix="runner", default_colour=_RUNNER_COLOUR,
                    dimensions_for=partial(_plot_dimensions, runner=True), metadata=metadata)

    return App(app_ui, server)
