"""Render the same series and labels as the static plot in Plotly."""

from html import escape
from math import ceil, sqrt

import pandas as pd
import plotly.graph_objects as go
from mizani.palettes import hue_pal
from plotly.subplots import make_subplots

from .plot import _PreparedPlot, _style_observations

_HOVER_FIELDS = {
    "Date": "Date", "repo": "Source", "site": "Site", "output": "Output",
    "variable": "Column", "value": "Value", "Lon": "Longitude", "Lat": "Latitude",
    "stand": "Stand", "patch": "Patch", "pft": "PFT", "indiv": "Individual",
    "layer": "Soil layer (file index)", "simulation": "Simulation",
    "instruction_file": "Instruction file", "run_id": "Run",
}
_OBSERVATION_HOVER_FIELDS = {
    **{column: _HOVER_FIELDS[column] for column in ("Date", "site", "output", "variable", "value")},
    "observation_label": "Observation", "units": "Units", "temporal_resolution": "Temporal resolution",
}


def _hover_text(data: pd.DataFrame, plot: _PreparedPlot, *, observation: bool = False) -> list[str]:
    fields = _OBSERVATION_HOVER_FIELDS if observation else _HOVER_FIELDS
    columns = [column for column in fields if column in data]
    if not observation:
        columns += [column for column in data if column.startswith("param:")]
    text = []
    for values in data[columns].itertuples(index=False, name=None):
        row = dict(zip(columns, values))
        pair = row["output"], row["variable"]
        row["variable"] = plot.labels.pair_labels.get(pair, row["variable"])
        text.append("<br>".join(
            f"{escape(fields.get(column, column.removeprefix('param:')))}: "
            f"{escape('Not overridden' if pd.isna(value) else str(value))}"
            for column, value in row.items() if not pd.isna(value) or column.startswith("param:")
        ))
    return text


def _observation_trace(plot: _PreparedPlot, series: pd.DataFrame, colour: str, index: int,
                       label: str, show_legend: bool) -> go.Scatter:
    lines, points = series["_obs_line"].any(), series["_obs_point"].any()
    mode = ("lines+markers" if points else "lines") if lines else "markers"
    dashes = ("dash", "dot", "dashdot")
    shapes = ("circle", "square", "diamond", "triangle-up", "triangle-down")
    # Use breaks in a single trace, even for a product with many gaps.
    dates, values, text, sizes = [], [], [], []
    previous = None
    fields = ["Date", "value", "_obs_segment", "_obs_point"]
    rows = series[fields].itertuples(index=False, name=None)
    for (date, value, segment, point), hover in zip(rows, _hover_text(series, plot, observation=True)):
        if lines and previous is not None and segment != previous:
            dates.append(None)
            values.append(None)
            text.append("")
            sizes.append(0)
        dates.append(date.isoformat())
        values.append(value)
        text.append(hover)
        sizes.append(7 if point else 0)
        previous = segment
    return go.Scatter(
        x=dates, y=values, mode=mode, name=escape(label),
        legendgroup=f"observation:{series['observation_id'].iloc[0]}", showlegend=show_legend,
        line={"color": colour, "dash": dashes[index % len(dashes)], "width": 3.5},
        marker={"color": "white", "size": sizes if points and lines else 7,
                "symbol": shapes[index % len(shapes)], "line": {"color": colour, "width": 1.8}},
        text=text, hovertemplate="%{text}<extra></extra>", connectgaps=False,
    )


def interactive_plot(plot: _PreparedPlot, observation_style: str = "auto") -> go.Figure:
    panels = (list(plot.data.groupby(plot.facets, observed=True, dropna=False))
              if plot.facets else [((), plot.data)])
    count = len(panels)
    cols = ceil(sqrt(count))
    rows = ceil(count / cols)
    titles = [
        "<br>".join(escape(label) for label in plot.labels.facet_values(
            dict(zip(plot.facets, map(str, key if isinstance(key, tuple) else (key,))))
        ).values())
        for key, _ in panels
    ]
    fig = make_subplots(
        rows=rows, cols=cols,
        specs=[[{} if row * cols + col < count else None for col in range(cols)] for row in range(rows)],
        subplot_titles=titles,
        shared_xaxes="all", shared_yaxes="all" if plot.common_yaxis else False,
        horizontal_spacing=0.14 / cols,
        vertical_spacing=min(0.24, 0.09 + 0.05 * len(plot.facets)) / rows,
    )
    colours = plot.data["_plot_colour"]
    categories = colours.cat.categories
    palette = dict(zip(categories, hue_pal()(len(categories)))) if len(categories) else {}
    labels = plot.observation_labels()
    styled = _style_observations(plot, observation_style)
    observation_indices = {source_id: i for i, source_id in enumerate(labels)}
    seen = set()
    seen_observations = set()
    for index, (_, panel) in enumerate(panels):
        row, col = divmod(index, cols)
        for _, series in panel.groupby("_plot_series", sort=False):
            series = series.sort_values("Date", kind="stable")
            value = series["_plot_colour"].iloc[0]
            missing = pd.isna(value)
            group = "missing" if missing else str(colours.cat.categories.get_loc(value))
            label = plot.labels.label(plot.colour, None if missing else str(value))
            # The widget serializer can turn datetime64[ns] arrays into integers.
            dates = [date.isoformat() if pd.notna(date) else None for date in series["Date"]]
            fig.add_trace(go.Scatter(
                x=dates, y=series["value"], mode="lines",
                name=escape(label), legendgroup=group, showlegend=group not in seen,
                line={"color": "#7f7f7f" if missing else palette[value]},
                text=_hover_text(series, plot), hovertemplate="%{text}<extra></extra>",
                connectgaps=False,
            ), row=row + 1, col=col + 1)
            seen.add(group)
        if labels:
            observations = styled
            for dimension in plot.facets:
                value = panel[dimension].iloc[0]
                keep = observations[dimension].isna() if pd.isna(value) else observations[dimension].eq(value)
                observations = observations.loc[keep]
            for _, series in observations.groupby("_obs_series", sort=False):
                source_id = series["observation_id"].iloc[0]
                colour = palette.get(series["_plot_colour"].iloc[0], "#7f7f7f")
                trace = _observation_trace(plot, series, colour, observation_indices[source_id],
                                           labels[source_id], source_id not in seen_observations)
                fig.add_trace(trace, row=row + 1, col=col + 1)
                seen_observations.add(source_id)
        # A partially filled final row can leave the bottom tick labels hidden.
        if index + cols >= count:
            fig.update_xaxes(showticklabels=True, title_text="Date", row=row + 1, col=col + 1)
    fig.update_xaxes(type="date", showline=True, mirror=True, automargin=True)
    fig.update_yaxes(showline=True, mirror=True, automargin=True)
    fig.update_annotations(font_size=12)
    fig.update_layout(
        template="plotly_white", hovermode="closest", height=max(540, rows * 300),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend={"title": plot.colour_title, "orientation": "h", "y": -0.20},
        margin={"t": 40 + 12 * len(plot.facets), "b": 56, "l": 55, "r": 18},
    )
    return fig
