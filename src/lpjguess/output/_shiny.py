"""Shared Shiny controls and rendering for output explorers."""

from collections.abc import Callable, Mapping
from dataclasses import replace

import pandas as pd
from plotly.graph_objects import FigureWidget
from shiny import Inputs, reactive, render, req, ui
from shinywidgets import output_widget, render_plotly

from ._explorer import PlotOptions, Result, capture, column_sets, comparison_metrics, keep_selection, plot_image
from ._interactive import interactive_plot
from ._inventory import format_file_size
from .metadata import OutputMetadata
from .observations import _model_rows, _OBSERVATION_MESSAGES
from .plot import _DIMENSIONS, _OBSERVATION_STYLES, _plot_dimensions, _prepare_plot


_PLOT_STYLE = """
/* Use the page's foreground and keep grid opacity separate from stroke colour. */
.lpjguess-interactive-plot .gridlayer path,
.lpjguess-interactive-plot .zerolinelayer path {
    stroke: currentColor !important;
    stroke-opacity: 0.12 !important;
}
.lpjguess-interactive-plot .hoverlayer .hovertext path {
    fill: var(--bs-body-bg, white) !important;
    fill: contrast-color(currentColor) !important;
    stroke: currentColor !important;
    stroke-opacity: 0.3 !important;
}
.lpjguess-interactive-plot .hoverlayer .hovertext text {
    fill: currentColor !important;
}
"""

_FILES_STYLE = """
.lpjguess-files .shiny-data-grid {
    scrollbar-gutter: stable;
}
.lpjguess-files table {
    /* Keep virtualized rows from resizing the columns as they come into view. */
    table-layout: fixed;
}
.lpjguess-files th:nth-last-child(3),
.lpjguess-files th:last-child {
    width: 6rem !important; /* Size and status */
}
.lpjguess-files th:nth-last-child(2) {
    width: 9.5rem !important; /* Modified */
}
/* Reserve space for the repo path in DAVE and the file path in runner. */
.lpjguess-files th:first-child:nth-last-child(6),
.lpjguess-files th:nth-child(5):nth-last-child(4) {
    width: 22rem !important;
}
.lpjguess-files td:not(.lpjguess-file-size) {
    white-space: normal;
    overflow-wrap: anywhere;
}
.lpjguess-file-size {
    font-size: 0 !important;
    white-space: nowrap;
}
.lpjguess-file-size::after {
    content: var(--lpjguess-size-label);
    content: var(--lpjguess-size-label) / " bytes";
    font-size: 1rem;
}
"""


def file_grid(data: pd.DataFrame) -> render.DataGrid:
    # The grid sorts the original numeric column. Styles change its display only.
    return render.DataGrid(data, width="100%", styles=[
        {
            "rows": row, "cols": "size", "class": "lpjguess-file-size",
            "style": {"--lpjguess-size-label": f'"{format_file_size(size)}"'},
        }
        for row, size in enumerate(data["size"])
    ])


def plot_controls(default_facets: tuple[str, ...], default_colour: str = "column",
                  dimensions: Mapping[str, str] = _DIMENSIONS, *, show_observations: bool = False):
    return ui.TagList(
        ui.h4("Plot options"),
        ui.input_select("column_mode", "Data columns", {
            "common": "Common columns (all if none shared)",
            "all": "All columns",
            "selected": "Choose columns",
        }),
        ui.panel_conditional(
            "input.column_mode === 'selected'",
            ui.input_selectize("columns", "Choose data columns", [], multiple=True),
        ),
        ui.input_selectize("facet", "Facet by", dict(dimensions), selected=list(default_facets), multiple=True),
        ui.input_select("colour", "Colour by", dict(dimensions), selected=default_colour),
        ui.input_select("observation_style", "Observation style", _OBSERVATION_STYLES)
        if show_observations else None,
        ui.input_select("yaxis", "Y-axis scales", {
            "auto": "Automatic (by output count)", "shared": "Shared", "free": "Independent",
        }),
    )


def explorer_tabs(*extra_tabs):
    return ui.navset_tab(
        ui.nav_panel(
            "Plot",
            ui.p("Hover for details, drag to zoom, or click a legend entry to hide or show its lines.",
                 class_="text-body-secondary mt-3"),
            ui.tags.style(_PLOT_STYLE),
            ui.div(output_widget("plot"), class_="lpjguess-interactive-plot"),
            ui.output_ui("metrics"),
            ui.div(
                ui.download_button("download_png", "Download PNG"),
                ui.download_button("download_pdf", "Download PDF"),
                ui.download_button("download_data", "Download CSV"),
                class_="d-flex flex-wrap gap-2 mt-3",
            ),
        ),
        ui.nav_panel(
            "Data preview",
            ui.p("First 100 plotted rows. CSV downloads include all plotted rows.",
                 class_="text-body-secondary mt-3"),
            ui.output_data_frame("preview"),
        ),
        *extra_tabs,
        ui.nav_panel("Files", ui.tags.style(_FILES_STYLE),
                     ui.div(ui.output_data_frame("files"), class_="lpjguess-files")),
        ui.nav_panel("Python code", ui.output_code("code")),
    )


def plot_server(input: Inputs, *,
                load: Callable[[], Result[pd.DataFrame]],
                file_keys: tuple[str, ...],
                default_facets: Callable[[], tuple[str, ...]],
                multiple_outputs: Callable[[], bool],
                code_for: Callable[[PlotOptions], str],
                file_prefix: str,
                default_colour: str = "column",
                dimensions_for: Callable[[pd.DataFrame], dict[str, str]] = _plot_dimensions,
                metadata: Mapping[str, OutputMetadata] | None = None) -> None:
    last_columns, last_dimensions = None, None

    @reactive.calc
    def choices():
        data = load().value
        if data is None:
            return [], [], {}
        model = _model_rows(data)
        common, all_columns = column_sets(model, file_keys)
        return common, all_columns, dimensions_for(model)

    @reactive.effect
    def sync_plot_controls():
        nonlocal last_columns, last_dimensions
        common, all_columns, dimensions = choices()
        if not all_columns:
            return
        with reactive.isolate():
            if all_columns != last_columns:
                ui.update_selectize("columns", choices=all_columns,
                                    selected=keep_selection(input.columns() or (), all_columns, common or all_columns))
                last_columns = all_columns
            if dimensions != last_dimensions:
                titles = {key: f"Parameter: {title}" if key.startswith("param:") else title
                          for key, title in dimensions.items()}
                ui.update_selectize("facet", choices=titles,
                                    selected=keep_selection(input.facet() or (), dimensions, default_facets()))
                kept_colour = keep_selection((input.colour(),), dimensions, (default_colour, "column"))
                ui.update_select("colour", choices=titles, selected=kept_colour[0])
                last_dimensions = dimensions

    @reactive.calc
    def options():
        common, all_columns, dimensions = choices()
        if not all_columns:
            return Result[PlotOptions]()
        mode = input.column_mode()
        columns = tuple(input.columns() or ()) if mode == "selected" else tuple(
            (common or all_columns) if mode == "common" else all_columns
        )
        facets, colour = tuple(input.facet() or ()), input.colour()
        if not columns or not set(columns) <= set(all_columns):
            return Result[PlotOptions](error="Select one or more available data columns.")
        if not facets or not set(facets) <= dimensions.keys():
            return Result[PlotOptions](error="Select one or more available faceting dimensions.")
        if colour not in dimensions:
            return Result[PlotOptions](error="Select an available colouring dimension.")
        scale = input.yaxis()
        return Result(PlotOptions(columns, multiple_outputs() if scale == "auto" else scale == "shared",
                                  facets, colour))

    # Style changes only affect rendering and generated code, not preparation or scores.
    def observation_style():
        return input.observation_style() if "observation_style" in input else "auto"

    @reactive.calc
    def plotted_data():
        data, selected = load().value, options().value
        return data[data["variable"].isin(selected.columns)] if data is not None and selected is not None else None

    @reactive.calc
    def prepared():
        data, selected = load().value, options().value
        if data is None or selected is None:
            return Result()
        return capture(lambda: _prepare_plot(
            data, selected.columns, selected.common_yaxis, selected.facets, selected.colour,
            metadata, dimensions=choices()[2],
        ))

    @reactive.calc
    def interactive():
        ready = prepared().value
        return capture(lambda: interactive_plot(ready, observation_style())) if ready is not None else Result()

    @render.ui
    def messages():
        loaded = load()
        results = [loaded, options(), prepared(), interactive()]
        errors = list(dict.fromkeys(result.error for result in results if result.error))
        warnings = [warning for result in results for warning in result.warnings]
        if loaded.value is not None:
            warnings.extend(loaded.value.attrs.get(_OBSERVATION_MESSAGES, ()))
        return ui.TagList(*(
            ui.div(ui.tags.ul(*(ui.tags.li(message) for message in dict.fromkeys(messages)), class_="mb-0"),
                   role="alert", class_=f"alert alert-{kind}")
            for messages, kind in ((errors, "danger"), (warnings, "warning")) if messages
        ))

    @render_plotly
    def plot():
        figure = interactive().value
        if figure is not None:
            widget = FigureWidget(figure)
            widget._config.update(displaylogo=False, scrollZoom=True, responsive=True)
            return widget

    @render.ui
    def metrics():
        ready = prepared().value
        if ready is None:
            return None
        if ready.observations.empty:
            data = load().value
            if data is not None and "source_kind" in data:
                measured = data.loc[data["source_kind"].eq("observation") & data["value"].notna(), "variable"]
                if not measured.empty:
                    return ui.p("Include ", ui.strong(", ".join(sorted(measured.unique()))),
                                " under Data columns to compare with observations.",
                                class_="text-body-secondary mt-3")
            return None
        comparisons = comparison_metrics(ready)
        table = comparisons.to_html(index=False, border=0, na_rep="—", float_format="{:.4g}".format,
                                    classes="table table-sm align-middle", escape=True)
        return ui.div(
            ui.h4("Observation comparison"),
            ui.div(ui.HTML(table), class_="table-responsive"),
            class_="mt-3",
        )

    @render.data_frame
    def preview():
        data = plotted_data()
        if data is not None:
            return render.DataGrid(data.head(100))

    @render.code
    def code():
        selected = options().value
        return code_for(replace(selected, observation_style=observation_style())) if selected is not None else ""

    @render.download_button(filename=f"{file_prefix}-data.csv")
    def download_data():
        data = plotted_data()
        req(data is not None)
        yield data.to_csv(index=False)

    @render.download_button(filename=f"{file_prefix}-plot.png")
    def download_png():
        ready = prepared().value
        req(ready is not None)
        yield plot_image(ready, "png", observation_style())

    @render.download_button(filename=f"{file_prefix}-plot.pdf")
    def download_pdf():
        ready = prepared().value
        req(ready is not None)
        yield plot_image(ready, "pdf", observation_style())
