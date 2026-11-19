import pandas as pd

from lpjguess.output import read_dave
from lpjguess.output._explorer import plot_image
from lpjguess.output._interactive import interactive_plot
from lpjguess.output.plot import _prepare_plot


def test_interactive_plot_shares_series_labels_and_scales_with_static_plot(write_output):
    rows = "Year Day patch MRS\n2024 0 0 1\n2024 1 0 2\n2024 0 1 10\n2024 1 1 20\n"
    repo = write_output("dave_lai", rows)
    write_output("dave_cmass", rows)
    data = read_dave(repo, ["dave_lai", "dave_cmass"], "SiteA")
    plot = _prepare_plot(data, "MRS", True, ("output", "column"), "patch")
    figure = interactive_plot(plot)
    assert {annotation.text for annotation in figure.layout.annotations} == {
        "LAI<br>MRS (m2/m2)", "C Mass<br>MRS (kgC/m2)",
    }
    assert len(figure.data) == 4
    assert {trace.name for trace in figure.data if trace.showlegend} == {"Patch 0", "Patch 1"}
    assert {tuple(trace.y) for trace in figure.data} == {(1, 2), (10, 20)}
    assert all(tuple(trace.x) == ("2024-01-01T00:00:00", "2024-01-02T00:00:00") for trace in figure.data)
    assert figure.layout.xaxis.type == "date"
    assert figure.layout.xaxis.matches or figure.layout.xaxis2.matches
    assert figure.layout.yaxis.matches or figure.layout.yaxis2.matches
    independent = interactive_plot(_prepare_plot(data, "MRS", False, ("output", "column"), "patch"))
    assert independent.layout.yaxis.matches is None and independent.layout.yaxis2.matches is None
    assert plot_image(plot, "png").startswith(b"\x89PNG")
    assert plot_image(plot, "pdf").startswith(b"%PDF")


def test_hover_escapes_user_controlled_text_and_preserves_missing_values(write_output):
    repo = write_output("dave_lai", "Year Day MRS\n2024 0 1\n2024 1 NA\n2024 2 3\n",
                        site="<Site>")
    data = read_dave(repo, "dave_lai", "<Site>")
    figure = interactive_plot(_prepare_plot(data, "MRS", True, ("site",), "column"))
    trace, = figure.data
    assert trace.connectgaps is False
    assert pd.isna(trace.y[1])
    assert "Site: &lt;Site&gt;" in trace.text[0]
    assert "Column: MRS (m2/m2)" in trace.text[0]
    assert "Value:" not in trace.text[1]
    assert figure.layout.annotations[0].text == "&lt;Site&gt;"


def test_soil_depth_labels_appear_in_interactive_facets_and_legend(write_output):
    repo = write_output("dave_soil_state", "Year Day layer depth_top depth_bottom wmass\n"
                        "2024 0 0 0 100 2\n2024 1 0 0 100 3\n"
                        "2024 0 1 100 350 4\n2024 1 1 100 350 5\n")
    data = read_dave(repo, "dave_soil_state", "SiteA")
    figure = interactive_plot(_prepare_plot(data, "wmass", False, ("layer",), "layer"))
    depths = {"Layer 1 (0-10 cm)", "Layer 2 (10-35 cm)"}
    assert {annotation.text for annotation in figure.layout.annotations} == depths
    assert {trace.name for trace in figure.data} == depths
