import pandas as pd
import pytest
from matplotlib import pyplot as plt
from matplotlib.text import Text

import lpjguess.output.plot as plot
from lpjguess.output import plot_dave
from lpjguess.output.metadata import OutputMetadata


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def figure_text(figure):
    return {text.get_text() for text in figure.findobj(Text) if text.get_visible()}


@pytest.fixture
def two_outputs(write_output):
    repo = write_output("dave_lai", "Year Day MRS total first\n2024 0 1 2 3\n2024 1 2 3 4\n")
    write_output("dave_alai", "Year Day total MRS second\n2024 0 4 5 6\n2024 1 5 6 7\n")
    return repo


def test_plot_defaults_to_shared_columns_and_fixed_scales_for_multiple_outputs(two_outputs):
    p = plot_dave(two_outputs, ("dave_lai", "dave_alai"), "SiteA")
    assert p.data["variable"].unique().tolist() == ["MRS", "total"]
    figure = p.draw()
    assert len(figure.axes) == 2
    assert len({ax.get_ylim() for ax in figure.axes}) == 1
    assert {"Column", "Date", "MRS (m2/m2)", "total (m2/m2)"} <= figure_text(figure)
    assert "Value" not in figure_text(figure)


@pytest.mark.parametrize(("common_yaxis", "scales_match"), [(None, False), (True, True), (False, False)])
def test_one_output_uses_free_y_scales_unless_overridden(write_output, common_yaxis, scales_match):
    repo = write_output("dave_lai", "Year Day MRS\n2024 0 1\n2024 1 2\n")
    write_output("dave_lai", "Year Day MRS\n2024 0 100\n2024 1 200\n", site="SiteB")
    figure = plot_dave(repo, "dave_lai", ("SiteA", "SiteB"), common_yaxis=common_yaxis).draw()
    assert len(figure.axes) == 2
    assert (figure.axes[0].get_ylim() == figure.axes[1].get_ylim()) == scales_match
    assert figure.axes[0].get_xlim() == figure.axes[1].get_xlim()


def test_explicit_columns_accept_a_string_and_noncommon_columns(two_outputs):
    p = plot_dave(two_outputs, ("dave_lai", "dave_alai"), "SiteA", columns=("first", "second"))
    assert set(zip(p.data["output"], p.data["variable"])) == {
        ("dave_lai", "first"), ("dave_alai", "second"),
    }
    assert set(plot_dave(two_outputs, "dave_lai", "SiteA", columns="MRS").data["variable"]) == {"MRS"}
    with pytest.raises(ValueError, match="not present in the data: missing, other"):
        plot_dave(two_outputs, "dave_lai", "SiteA", columns=["MRS", "missing", "other"])


def test_disjoint_outputs_explain_which_columns_each_output_has(write_output):
    repo = write_output("dave_lai", "Year first\n2024 1\n")
    write_output("dave_alai", "Year second\n2024 2\n")
    with pytest.raises(ValueError, match="No columns are present in all outputs") as error:
        plot_dave(repo, ("dave_lai", "dave_alai"), "SiteA")
    assert "dave_lai: first" in str(error.value)
    assert "dave_alai: second" in str(error.value)


def test_plot_accepts_scalar_facets_and_unambiguous_abbreviations(two_outputs):
    figure = plot_dave(two_outputs, "dave_lai", "SiteA", columns="MRS", facet_by="col",
                       colour_by="sit").draw()
    assert {"MRS (m2/m2)", "Site", "SiteA"} <= figure_text(figure)


@pytest.mark.parametrize(("options", "message"), [
    ({"facet_by": "unknown"}, "Invalid facet_by"),
    ({"colour_by": "unknown"}, "Invalid colour_by"),
    ({"colour_by": "p"}, "Invalid colour_by"),
    ({"facet_by": "patch"}, "facet_by dimension 'patch' is not present"),
    ({"colour_by": "layer"}, "colour_by dimension 'layer' is not present"),
])
def test_plot_validates_facet_and_colour_choices(two_outputs, options, message):
    with pytest.raises(ValueError, match=message):
        plot_dave(two_outputs, "dave_lai", "SiteA", **options)


@pytest.mark.parametrize(("dimension", "alternative"), [
    ("repo", "other"), ("site", "SiteB"), ("output", "dave_alai"), ("variable", "total"),
    ("Lon", 151), ("Lat", -34), ("stand", 1), ("patch", 1), ("pft", "XYZ"),
    ("indiv", 1), ("layer", 1), ("patch", None),
])
def test_separate_series_are_never_connected(monkeypatch, dimension, alternative):
    first = pd.DataFrame({
        "Date": pd.to_datetime(["2024-01-01", "2024-01-02"]), "value": [1, 2],
        "repo": "dave", "site": "SiteA", "output": "dave_lai", "variable": "MRS",
        "Lon": 150, "Lat": -33, "stand": 0, "patch": 0, "pft": "MRS", "indiv": 0, "layer": 0,
    })
    second = first.assign(**{dimension: alternative, "value": [10, 20]})
    data = pd.concat([first, second], ignore_index=True)
    monkeypatch.setattr(plot, "read_dave", lambda *args, **kwargs: data)
    # Choose one panel and a colour that both series share.
    colour = "repo" if dimension == "site" else "site"
    figure = plot_dave("dave", "dave_lai", "SiteA", columns=("MRS", "total") if dimension == "variable"
                       else "MRS", facet_by=(), colour_by=colour).draw()
    assert len(figure.axes) == 1
    assert sorted(tuple(line.get_ydata()) for line in figure.axes[0].lines) == [(1, 2), (10, 20)]


def test_numeric_identifiers_get_discrete_legend_and_separate_lines(write_output):
    repo = write_output("dave_lai", "Year Day patch MRS\n2024 0 0 1\n2024 1 0 2\n"
                        "2024 0 2 10\n2024 1 2 20\n")
    figure = plot_dave(repo, "dave_lai", "SiteA", colour_by="patch").draw()
    assert {"Patch", "Patch 0", "Patch 2"} <= figure_text(figure)
    assert len({line.get_color() for line in figure.axes[0].lines}) == 2


@pytest.mark.parametrize("names", [("first", "second"), ("first/dave", "second/dave")])
def test_repository_labels_shorten_only_unambiguous_paths(write_output, names):
    rows = "Year Day MRS\n2024 0 1\n2024 1 2\n"
    repos = [write_output("dave_lai", rows, repo=name) for name in names]
    p = plot_dave(repos, "dave_lai", "SiteA", facet_by="repo", colour_by="repo")
    labels = {repo.name for repo in repos} if len({repo.name for repo in repos}) == 2 else set(map(str, repos))
    assert labels <= figure_text(p.draw())
    assert set(p.data["repo"]) == set(map(str, repos))


def test_joint_facets_keep_units_specific_to_each_output(write_output):
    repo = write_output("dave_lai", "Year Day MRS\n2024 0 1\n2024 1 2\n")
    write_output("dave_cmass", "Year Day MRS\n2024 0 3\n2024 1 4\n")
    outputs = ("dave_lai", "dave_cmass")
    figure = plot_dave(repo, outputs, "SiteA", facet_by=("output", "column"), colour_by="site").draw()
    assert {"LAI\nMRS (m2/m2)", "C Mass\nMRS (kgC/m2)"} <= figure_text(figure)
    with pytest.warns(UserWarning, match="Multiple units across outputs for columns: MRS"):
        figure = plot_dave(repo, outputs, "SiteA").draw()
    assert {"MRS", "SiteA\nLAI (m2/m2)", "SiteA\nC Mass (kgC/m2)"} <= figure_text(figure)


def test_colliding_output_labels_stay_distinct(two_outputs):
    figure = plot_dave(two_outputs, ("dave_lai", "dave_alai"), "SiteA",
                       facet_by="output", colour_by="output").draw()
    assert {"LAI (m2/m2) [dave_lai]", "LAI (m2/m2) [dave_alai]"} <= figure_text(figure)


def test_missing_metadata_warns_and_custom_metadata_can_supply_labels(write_output):
    repo = write_output("other", "Year Day a b\n2024 0 1 2\n2024 1 3 4\n")
    with pytest.warns(UserWarning, match="No metadata found for outputs: other"):
        figure = plot_dave(repo, "other", "SiteA", facet_by="output").draw()
    assert {"other", "a", "b"} <= figure_text(figure)
    custom = {"file_other.out": OutputMetadata("Water", units="mm", column_labeller=lambda _: "Amount")}
    figure = plot_dave(repo, "other", "SiteA", facet_by=("output", "column"), metadata=custom).draw()
    text = figure_text(figure)
    assert {"Water\nAmount (mm) [a]", "Water\nAmount (mm) [b]"} <= text
    assert {"Amount (mm) [a]", "Amount (mm) [b]"} <= text


def test_conflicting_column_names_fall_back_to_raw_name(two_outputs):
    metadata = {
        "dave_lai": OutputMetadata("First", units="mm", column_labeller=lambda _: "First name"),
        "dave_alai": OutputMetadata("Second", units="mm", column_labeller=lambda _: "Second name"),
    }
    with pytest.warns(UserWarning, match="Conflicting column names across outputs for: MRS"):
        figure = plot_dave(two_outputs, ("dave_lai", "dave_alai"), "SiteA", columns="MRS",
                           metadata=metadata).draw()
    assert "MRS (mm)" in figure_text(figure)


def test_soil_state_depths_label_facets_and_legend(write_output):
    repo = write_output(
        "dave_soil_state",
        "Year Day layer depth_top depth_bottom wmass temp\n2024 0 0 0 100 1 21\n"
        "2024 1 0 0 100 2 22\n2024 0 1 100 350 10 15\n2024 1 1 100 350 20 16\n",
    )
    fig = plot_dave(repo, "dave_soil_state", "SiteA", columns="wmass",
                    facet_by="layer", colour_by="layer").draw()
    assert {"Layer 1 (0-10 cm)", "Layer 2 (10-35 cm)"} <= figure_text(fig)
    with pytest.warns(UserWarning, match="Multiple units for plotted columns in outputs: dave_soil_state"):
        fig = plot_dave(repo, "dave_soil_state", "SiteA", facet_by="output").draw()
    assert {"Soil", "wmass (mm)", "temp (°C)"} <= figure_text(fig)


@pytest.mark.parametrize(("geometry", "expected", "warning"), [
    ("layer", "Layer 1", None),
    ("layer depth_top depth_bottom", "Layer 1", "Soil layer depths vary"),
])
def test_older_or_inconsistent_soil_depths_fall_back(write_output, geometry, expected, warning):
    depths = (" 0 100", " 0 200") if warning else ("", "")
    repo = write_output("dave_soil_state", f"Year Day {geometry} wmass\n"
                        f"2024 0 0{depths[0]} 1\n2024 1 0{depths[1]} 2\n")
    if warning:
        with pytest.warns(UserWarning, match=warning):
            figure = plot_dave(repo, "dave_soil_state", "SiteA", facet_by="layer").draw()
    else:
        figure = plot_dave(repo, "dave_soil_state", "SiteA", facet_by="layer").draw()
    assert expected in figure_text(figure)


def test_soil_properties_derive_depths_before_filtering_out_geometry(write_output):
    repo = write_output("dave_soil_properties",
                        "Year layer thickness depth_bot ph\n2023 0 150 350 7\n2024 0 150 350 7\n")
    p = plot_dave(repo, "dave_soil_properties", "SiteA", columns="ph", facet_by="layer")
    assert set(p.data["variable"]) == {"ph"}
    assert "Layer 1 (20-35 cm)" in figure_text(p.draw())


def test_empty_plot_selection_reports_missing_data(two_outputs):
    with pytest.raises(ValueError, match="No output data to plot"):
        plot_dave(two_outputs, [], "SiteA")
