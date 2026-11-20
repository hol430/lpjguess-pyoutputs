"""Render the same series and labels as the static plot in Plotly."""

from html import escape
from math import ceil, sqrt

import pandas as pd
import plotly.graph_objects as go
from mizani.palettes import hue_pal
from plotly.subplots import make_subplots

from .plot import _PreparedPlot

_HOVER_FIELDS = {
    "Date": "Date", "repo": "Source", "site": "Site", "output": "Output",
    "variable": "Column", "value": "Value", "Lon": "Longitude", "Lat": "Latitude",
    "stand": "Stand", "patch": "Patch", "pft": "PFT", "indiv": "Individual",
    "layer": "Soil layer (file index)", "simulation": "Simulation",
    "instruction_file": "Instruction file", "run_id": "Run",
}


def _hover_text(data: pd.DataFrame, plot: _PreparedPlot) -> list[str]:
    columns = [column for column in _HOVER_FIELDS if column in data]
    columns += [column for column in data if column.startswith("param:")]
    text = []
    for values in data[columns].itertuples(index=False, name=None):
        row = dict(zip(columns, values))
        pair = row["output"], row["variable"]
        row["variable"] = plot.labels.pair_labels.get(pair, row["variable"])
        text.append("<br>".join(
            f"{escape(_HOVER_FIELDS.get(column, column.removeprefix('param:')))}: "
            f"{escape('Not overridden' if pd.isna(value) else str(value))}"
            for column, value in row.items() if not pd.isna(value) or column.startswith("param:")
        ))
    return text


def interactive_plot(plot: _PreparedPlot) -> go.Figure:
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
    seen = set()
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
