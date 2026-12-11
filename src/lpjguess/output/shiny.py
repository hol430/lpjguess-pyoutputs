"""Shiny explorer for repository-backed OzFlux outputs."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from ._explorer import PlotOptions, Result, SelectedData, capture, keep_selection, output_choices
from ._inventory import OutputFile, scan_outputs
from .metadata import OutputMetadata
from .observations import ObservationRegistry, _model_rows
from .read import RepoPath, _nonnegative, _ozflux_dir, _STALE_THRESHOLD, _validate_repos, read_dave

if TYPE_CHECKING:
    from shiny import App, Inputs, Outputs, Session

_FILE_KEYS = ("repo", "site", "output")


def _sources(repos: RepoPath | Sequence[RepoPath] | Mapping[str, RepoPath]) -> dict[str, str]:
    if isinstance(repos, Mapping):
        labels, paths = list(repos), list(repos.values())
    else:
        paths = [repos] if isinstance(repos, (str, Path)) else list(repos)
        labels = [""] * len(paths)
    if any(isinstance(path, str) and not path.strip() for path in paths):
        raise ValueError("Repository paths must be non-empty")
    result = {}
    for path, label in zip(_validate_repos([Path(path).expanduser() for path in paths]), labels):
        result.setdefault(str(path), label or path.name)
    return result


def _source_choices(sources: Mapping[str, str]) -> dict[str, str]:
    counts = Counter(sources.values())
    return {path: f"{label} [{path}]" if counts[label] > 1 else label for path, label in sources.items()}


def _common_sites(repos: Sequence[str]) -> tuple[str, ...]:
    def sites(repo: str) -> set[str]:
        root = _ozflux_dir(Path(repo))
        try:
            return {site.name for site in root.iterdir() if (site / "out").is_dir()}
        except OSError:
            return set()

    return tuple(sorted(set.intersection(*(sites(repo) for repo in repos)))) if repos else ()


@dataclass(frozen=True)
class _Snapshot:
    repos: tuple[str, ...]
    sites: tuple[str, ...]
    files: tuple[tuple[str, str, OutputFile], ...]
    outputs: tuple[str, ...]

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                (repo, site, file.output, file.size,
                 datetime.fromtimestamp(file.mtime_ns / 1e9), file.status)
                for repo, site, file in self.files
            ],
            columns=["repo", "site", "output", "size", "modified", "status"],
        )


def _scan(repos: tuple[str, ...], sites: tuple[str, ...], threshold: float) -> _Snapshot:
    records = []
    shared: set[str] | None = None
    for repo in repos:
        for site in sites:
            files = scan_outputs(_ozflux_dir(Path(repo)) / site / "out", threshold)
            available = {file.output for file in files if file.status == "Available"}
            shared = available if shared is None else shared & available
            records.extend((repo, site, file) for file in files)
    return _Snapshot(repos, sites, tuple(records), tuple(sorted(shared or ())))


def _read_selection(snapshot: _Snapshot, outputs: tuple[str, ...], threshold: float, *,
                    observations: ObservationRegistry | None = None,
                    metadata: Mapping[str, OutputMetadata] | None = None) -> pd.DataFrame:
    data = read_dave(snapshot.repos, outputs, snapshot.sites, stale_threshold_secs=threshold,
                     observations=observations, metadata=metadata)
    model = _model_rows(data)
    expected = len(snapshot.repos) * len(snapshot.sites) * len(outputs)
    if model.empty or len(model[list(_FILE_KEYS)].drop_duplicates()) != expected:
        raise ValueError("One or more selected output files contain no data rows.")
    return data


def _plot_code(snapshot: _Snapshot, outputs: tuple[str, ...], options: PlotOptions, threshold: float, *,
               uses_observations: bool = False, uses_metadata: bool = False) -> str:
    args = {
        "repos": list(snapshot.repos), "outputs": list(outputs), "sites": list(snapshot.sites),
        "columns": list(options.columns), "common_yaxis": options.common_yaxis,
        "facet_by": list(options.facets), "colour_by": options.colour,
        "stale_threshold_secs": threshold,
    }
    arguments = "\n".join(f"    {name}={value!r}," for name, value in args.items())
    setup = "from lpjguess.output import plot_dave\n\n"
    if uses_observations:
        setup += "# Use the ObservationRegistry passed to dave_shiny as `observations`.\n"
        arguments += "\n    observations=observations,"
    if uses_metadata:
        setup += "# Use the output metadata passed to dave_shiny as `metadata`.\n"
        arguments += "\n    metadata=metadata,"
    return f"{setup}plot = plot_dave(\n{arguments}\n)\nplot.show()"


def dave_shiny(
    repos: RepoPath | Sequence[RepoPath] | Mapping[str, RepoPath] = (),
    *,
    stale_threshold_secs: float = _STALE_THRESHOLD,
    refresh_interval: float = 5000,
    observations: ObservationRegistry | None = None,
    metadata: Mapping[str, OutputMetadata] | None = None,
) -> App:
    """Create a local Shiny app for exploring DAVE repository outputs.

    Pass paths to preselect repositories or a mapping of labels to paths.
    `stale_threshold_secs` is the allowed age relative to the newest output
    in each site. `refresh_interval` is in milliseconds. Set it to zero to
    check files only when selections change or Refresh files is clicked.
    Pass `observations` to include registered measurements in plots and downloads.
    """
    _nonnegative(stale_threshold_secs, "stale_threshold_secs")
    _nonnegative(refresh_interval, "refresh_interval")
    initial_sources = _sources(repos)

    from shiny import App, reactive, render, ui

    from ._shiny import explorer_tabs, file_grid, plot_controls, plot_server

    def default_facets(sources: Sequence[str]) -> tuple[str, ...]:
        return ("repo", "site", "output") if len(sources) > 1 else ("site", "output")

    app_ui = ui.page_sidebar(
        ui.sidebar(
            ui.h4("Sources"),
            ui.input_text_area("source_paths", "Repository directories", rows=3,
                               placeholder="Paste one directory per line"),
            ui.input_action_button("add_sources", "Add sources"),
            ui.p("Use directories on the machine running Shiny. Each needs benchmarks/ozflux/settings.ins.",
                 class_="text-body-secondary"),
            ui.input_selectize("sources", "Selected sources", _source_choices(initial_sources),
                               selected=list(initial_sources), multiple=True,
                               options={"items": list(initial_sources)}),
            ui.input_selectize("sites", "Sites shared by all sources", [], multiple=True),
            ui.input_selectize("outputs", "Outputs shared by all sites and sources", [], multiple=True),
            ui.input_action_button("refresh", "Refresh files"),
            ui.hr(),
            plot_controls(default_facets(tuple(initial_sources))),
            width=345,
        ),
        ui.output_ui("availability"),
        ui.output_ui("messages"),
        explorer_tabs(),
        title="DAVE output explorer",
        fillable=False,
    )

    def server(input: Inputs, output: Outputs, session: Session):
        sources = reactive.value(initial_sources)
        site_choices = reactive.value(())
        snapshot = reactive.value(_Snapshot((), (), (), ()))
        shared_outputs = reactive.value(())
        cache = SelectedData()

        @reactive.calc
        def selected_repos():
            return tuple(path for path in (input.sources() or ()) if path in sources.get())

        @reactive.effect
        @reactive.event(input.add_sources)
        def add_sources():
            paths = [path.strip() for path in input.source_paths().splitlines() if path.strip()]
            if not paths:
                return
            result = capture(lambda: _sources(paths))
            if result.error:
                ui.notification_show(result.error, type="error", duration=None)
                return
            added = result.value or {}
            combined = {**added, **sources.get()}
            selected = list(dict.fromkeys((*selected_repos(), *added)))
            sources.set(combined)
            ui.update_selectize("sources", choices=_source_choices(combined), selected=selected)
            ui.update_text_area("source_paths", value="")

        @reactive.effect
        def refresh_files():
            if refresh_interval:
                reactive.invalidate_later(refresh_interval / 1000)
            input.refresh()
            paths = selected_repos()
            choices = _common_sites(paths)
            sites = tuple(site for site in (input.sites() or ()) if site in choices)
            current = _scan(paths, sites, stale_threshold_secs)
            with reactive.isolate():
                if choices != site_choices.get():
                    site_choices.set(choices)
                if current != snapshot.get():
                    snapshot.set(current)
                if current.outputs != shared_outputs.get():
                    shared_outputs.set(current.outputs)

        @reactive.effect
        def sync_sites():
            choices = site_choices.get()
            with reactive.isolate():
                selected = keep_selection(input.sites() or (), choices, choices[:1])
                ui.update_selectize("sites", choices=list(choices), selected=selected)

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
            sites, outputs = tuple(input.sites() or ()), tuple(input.outputs() or ())
            if current.repos != selected_repos() or set(current.sites) != set(sites):
                return None
            if current.sites and outputs and set(outputs) <= set(current.outputs):
                return current, outputs
            return None

        @reactive.calc
        def load():
            chosen = selection()
            if chosen is None:
                return Result()
            current, outputs = chosen
            files = tuple(file for _, _, file in current.files if file.output in outputs)
            refresh = input.refresh() if observations is not None else None
            key = current.repos, current.sites, outputs, files, refresh
            return cache.read(key, lambda: _read_selection(current, outputs, stale_threshold_secs,
                                                           observations=observations, metadata=metadata))

        @render.ui
        def availability():
            current = snapshot.get()
            if not current.repos:
                message = "Add and select at least one source directory."
            elif not site_choices.get():
                message = "No sites with output directories are shared by all selected sources."
            elif not current.sites:
                message = "Select one or more sites shared by all selected sources."
            elif not current.outputs:
                message = "No fresh outputs are shared by all selected sites and sources. See Files for details."
            elif not selection():
                message = "Select one or more shared outputs."
            else:
                excluded = sum(file.status != "Available" for _, _, file in current.files)
                message = (f"{len(current.repos)} source(s), {len(current.sites)} site(s), "
                           f"{len(current.outputs)} shared fresh output(s). {excluded} file(s) excluded.")
            return ui.p(message, role="status", class_="text-body-secondary")

        @render.data_frame
        def files():
            return file_grid(snapshot.get().table())

        def code_for(options: PlotOptions) -> str:
            chosen = selection()
            return (_plot_code(*chosen, options, stale_threshold_secs, uses_observations=observations is not None,
                               uses_metadata=metadata is not None) if chosen is not None else "")

        plot_server(input, load=load, file_keys=_FILE_KEYS,
                    default_facets=lambda: default_facets(selected_repos()),
                    multiple_outputs=lambda: len(input.outputs() or ()) > 1,
                    code_for=code_for, file_prefix="dave", metadata=metadata)

    return App(app_ui, server)
