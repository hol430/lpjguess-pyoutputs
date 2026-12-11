import logging

import pandas as pd
import pytest
from shiny import App

from lpjguess.output import (ObservationRegistry, OutputMetadata, dave_shiny, plot_dave, plot_runner,
                             read_dave, read_runner, runner_shiny)
from lpjguess.output._explorer import PlotOptions
from lpjguess.output._interactive import interactive_plot
from lpjguess.output.plot import _prepare_plot
from lpjguess.output.shiny import _plot_code, _read_selection, _scan


ROWS = "Lon Lat Year Day Total MRS\n150 -30 2024 0 4 2\n150 -30 2024 1 5 3\n"


def measurements(site="SiteA", date="2024-01-04", value=3.5):
    return pd.DataFrame({"site": [site], "Date": [date], "value": [value]})


def registry(data, *, units="m2/m2", resolution="daily", output="dlai", column="Total", reference=False):
    result = ObservationRegistry()
    result.register("product", quantity="lai", temporal_resolution=resolution, units=units,
                    data=data, label="LAI product")
    result.bind("product", output=output, column=column, reference=reference)
    return result


def test_observations_use_explicit_site_and_column_and_keep_source_provenance(write_output):
    repos = [write_output("dlai", ROWS, repo=repo) for repo in ("first", "second")]
    for repo in repos:
        write_output("dlai", ROWS, site="SiteB", repo=repo.name)
    source = measurements()
    obs = registry(source, output="file_dlai.out")
    source["value"] = 999
    plain = read_dave(repos, "dlai", ("SiteA", "SiteB"))
    data = read_dave(repos, "dlai", ("SiteA", "SiteB"), observations=obs)
    model = data[data["source_kind"] == "model"]
    observed = data[data["source_kind"] == "observation"]
    assert "source_kind" not in plain
    assert model["value"].tolist() == plain["value"].tolist()
    assert observed[["site", "output", "variable", "value", "observation_id", "quantity", "units"]].values.tolist() == [
        ["SiteA", "dlai", "Total", 3.5, "product", "lai", "m2/m2"],
    ]
    assert observed["repo"].isna().all()
    assert observed["Date"].tolist() == [pd.Timestamp("2024-01-04")]


def test_compatible_sites_and_columns_log_unit_mismatches(write_output, caplog):
    repo = write_output("dlai", ROWS)
    obs = registry(measurements(), units="percent")
    obs.register("away", quantity="lai", temporal_resolution="daily", units="percent", data=measurements(site="SiteB"))
    obs.bind("away", output="dlai", column="Total")
    with caplog.at_level(logging.WARNING, logger="lpjguess.output.observations"):
        plot = plot_dave(repo, "dlai", "SiteA", columns="Total", observations=obs)
    assert len(plot.layers) == 1
    assert len(caplog.records) == 1
    assert "product" in caplog.text and "dlai.Total" in caplog.text
    assert "percent" in caplog.text and "m2/m2" in caplog.text

    metadata = {"file_dlai": OutputMetadata("LAI", units="m2/m2", column_units={"Total": "percent"},
                                             aggregation_level="gridcell", temporal_resolution="daily")}
    data = read_dave(repo, "dlai", "SiteA", observations=obs, metadata=metadata)
    assert set(data.loc[data["variable"] == "Total", "units"]) == {"percent"}
    assert data.loc[data["source_kind"] == "observation", "observation_id"].tolist() == ["product"]


def test_registry_rejects_patch_targets_and_loads_each_matching_source_once(write_output):
    repo = write_output("dlai", ROWS)
    loaded = []

    def load():
        loaded.append(True)
        return measurements()

    obs = registry(load)
    obs.bind("product", output="dlai", column="MRS")
    with pytest.raises(ValueError, match="patch-level"):
        obs.bind("product", output="dave_lai", column="total", reference=True)
    assert loaded == []
    data = read_dave(repo, "dlai", "SiteA", observations=obs)
    assert loaded == [True]
    assert set(data.loc[data["source_kind"] == "observation", "variable"]) == {"Total", "MRS"}


def test_gridcell_observations_stay_out_of_actual_patch_rows(write_output):
    repo = write_output("custom", "Year Day patch Total\n2024 0 0 1\n2024 0 1 2\n")
    metadata = {"custom": OutputMetadata("LAI", units="m2/m2", aggregation_level="gridcell",
                                           temporal_resolution="daily")}
    data = read_dave(repo, "custom", "SiteA", observations=registry(measurements(), output="custom"), metadata=metadata)
    assert data["source_kind"].eq("model").all()


def test_annual_and_monthly_observations_align_to_model_period_dates(write_output, caplog):
    repo = write_output("lai", "Year Total\n2024 3\n")
    annual = registry(measurements(date=2024), output="lai", resolution="annual")
    data = read_dave(repo, "lai", "SiteA", observations=annual)
    assert data["Date"].tolist() == [pd.Timestamp("2024-12-31")] * 2

    write_output("mlai", "Year Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec Total\n2024 " + "1 " * 12 + "12\n")
    monthly = registry(measurements(date="2024-02-29"), output="mlai", column="monthly", resolution="monthly")
    assert "Feb" in set(read_dave(repo, "mlai", "SiteA")["variable"])
    data = read_dave(repo, "mlai", "SiteA", observations=monthly)
    assert set(data["variable"]) == {"monthly", "Total"}
    assert data.loc[data["source_kind"] == "observation", "Date"].tolist() == [pd.Timestamp("2024-02-01")]
    assert (data.loc[data["source_kind"] == "model", "Date"] == pd.Timestamp("2024-02-01")).sum() == 1
    for column in ("Feb", "Total"):
        single_column = registry(measurements(), output="mlai", column=column, resolution="monthly")
        data = read_dave(repo, "mlai", "SiteA", observations=single_column)
        assert data["source_kind"].eq("model").all()
    assert "bind the 'monthly' series" in caplog.text


def test_static_and_interactive_markers_repeat_only_in_matching_facets(write_output):
    repos = [write_output("dlai", ROWS, repo=repo) for repo in ("first", "second")]
    for repo in repos:
        write_output("dlai", ROWS, site="SiteB", repo=repo.name)
    obs = registry(measurements(), resolution="8-day", reference=True)
    data = read_dave(repos, "dlai", ("SiteA", "SiteB"), observations=obs)
    plot = plot_dave(repos, "dlai", ("SiteA", "SiteB"), columns="Total", facet_by=("repo", "site"), observations=obs)
    assert sorted(len(axis.collections) for axis in plot.draw().axes) == [0, 0, 1, 1]
    assert len(plot_dave(repos, "dlai", "SiteA", columns="MRS", observations=obs).layers) == 1

    prepared = _prepare_plot(data, "Total", True, ("repo", "site"), "column")
    interactive = interactive_plot(prepared)
    markers = [trace for trace in interactive.data if trace.mode == "markers"]
    assert len(markers) == 2
    assert sum(trace.showlegend for trace in markers) == 1
    assert all(trace.name == "LAI product" and list(trace.y) == [3.5] for trace in markers)
    assert "Site: SiteA" in markers[0].text[0]
    assert "Source:" not in markers[0].text[0]


@pytest.fixture
def runner_jobs(tmp_path):
    (tmp_path / "index.toml").write_text('simulations = ["first", "second"]\n')
    for name in ("first", "second"):
        run = tmp_path / name
        run.mkdir()
        (run / "manifest.toml").write_text(
            f'name = "{name}"\nbase_ins = "SomeInstruction.ins"\nins_file = "model.ins"\nkey = "{name}"\n'
        )
        (run / "model.ins").write_text('file_dlai "custom.out"\n')
        (run / "custom.out").write_text(ROWS)
    return tmp_path


def test_runner_uses_explicit_site_map_and_preserves_run_identity(runner_jobs):
    obs = registry(measurements())
    mapping = {"SomeInstruction": "SiteA"}
    with pytest.raises(ValueError, match="site_map"):
        read_runner(runner_jobs, "dlai", observations=obs)
    data = read_runner(runner_jobs, "custom.out", observations=obs, site_map=mapping)
    observed = data.loc[data["source_kind"] == "observation"]
    assert len(observed) == 1 and observed["run_id"].isna().all()
    plot = plot_runner(runner_jobs, "dlai", columns="Total", facet_by="simulation", observations=obs, site_map=mapping)
    assert [len(axis.collections) for axis in plot.draw().axes] == [1, 1]
    assert isinstance(runner_shiny(runner_jobs, observations=obs, site_map=mapping), App)


def test_runner_rejects_site_mapping_for_multi_gridcell_jobs(runner_jobs):
    (runner_jobs / "first" / "custom.out").write_text(ROWS + "151 -30 2024 0 6 3\n")
    with pytest.raises(ValueError, match="single-gridcell.*SomeInstruction"):
        read_runner(runner_jobs, "dlai", observations=registry(measurements()), site_map={"SomeInstruction": "SiteA"})


def test_dave_shiny_selection_keeps_observations_out_of_the_file_count(write_output):
    repo = write_output("dlai", ROWS)
    obs = registry(measurements())
    snapshot = _scan((str(repo),), ("SiteA",), 10)
    data = _read_selection(snapshot, ("dlai",), 10, observations=obs)
    assert set(data["source_kind"]) == {"model", "observation"}
    assert isinstance(dave_shiny(repo, observations=obs), App)
    code = _plot_code(snapshot, ("dlai",), PlotOptions(("Total",), False, ("site",), "column"), 10,
                      uses_observations=True)
    namespace = {"observations": obs}
    exec(code.removesuffix("plot.show()"), namespace)
    assert len(namespace["plot"].layers) == 2

    metadata = {"dlai": OutputMetadata("LAI", aggregation_level="gridcell", temporal_resolution="daily")}
    skipped = _read_selection(snapshot, ("dlai",), 10, observations=obs, metadata=metadata)
    assert skipped["source_kind"].eq("model").all()
    assert "model units are missing" in skipped.attrs["observation_messages"][0]
