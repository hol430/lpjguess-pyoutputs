import os
from pathlib import Path

import pytest
from shiny import App

from lpjguess.output import dave_shiny, read_dave
from lpjguess.output._explorer import PlotOptions, SelectedData, column_sets, output_choices
from lpjguess.output.shiny import _common_sites, _plot_code, _read_selection, _scan, _source_choices, _sources


ROWS = "Year Day patch MRS\n2024 0 0 1\n2024 1 0 2\n"


def test_sources_validate_deduplicate_and_disambiguate(write_output):
    first = write_output("dave_lai", ROWS, repo="baseline/dave")
    second = write_output("dave_lai", ROWS, repo="experiment/dave")
    assert _sources({"Baseline": first, "Duplicate": first}) == {str(first): "Baseline"}
    assert _source_choices(_sources([first, second])) == {
        str(first): f"dave [{first}]", str(second): f"dave [{second}]",
    }
    with pytest.raises(ValueError, match="does not exist"):
        dave_shiny(first / "missing")


@pytest.mark.parametrize("options", [
    {"stale_threshold_secs": -1}, {"refresh_interval": float("nan")}, {"refresh_interval": True},
])
def test_app_validates_refresh_and_freshness_options(options):
    with pytest.raises(ValueError, match="non-negative finite"):
        dave_shiny(**options)


def test_inventory_matches_only_shared_available_outputs(write_output, monkeypatch):
    for source in ("first", "second"):
        for site in ("A", "B"):
            write_output("dave_lai", ROWS, repo=source, site=site)
    first = write_output("custom", ROWS, repo="first", site="A")
    second = write_output("dave_lai", ROWS, repo="second", site="C")
    write_output("unreadable", ROWS, repo="first", site="A")
    write_output("empty", "", repo="first", site="A")
    write_output("old", ROWS, repo="first", site="A")
    out = first / "benchmarks/ozflux/A/out"
    for file in out.iterdir():
        ns = {"old": 9, "dave_lai": 10}.get(file.stem, 20) * 10**9
        os.utime(file, ns=(ns, ns))
    access = os.access
    monkeypatch.setattr(os, "access", lambda path, flags: Path(path).stem != "unreadable" and access(path, flags))
    repos = (str(first), str(second))
    assert _common_sites(repos) == ("A", "B")
    current = _scan(repos, ("A", "B"), 10)
    assert current.outputs == ("dave_lai",)
    assert {record.output: record.status for repo, site, record in current.files
            if (repo, site) == (str(first), "A")} == {
        "custom": "Available", "dave_lai": "Available", "empty": "Empty",
        "old": "Stale", "unreadable": "Unreadable",
    }
    assert not _scan(repos, ("A", "B"), 9).outputs


def test_selected_data_is_reused_and_temporary_read_failures_can_retry(write_output):
    repo = write_output("dave_lai", ROWS)
    cache = SelectedData()
    key = object()
    calls = []

    def load():
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("Partial output")
        return read_dave(repo, "dave_lai", "SiteA")

    assert cache.read(key, load).error == "Partial output"
    result = cache.read(key, load)
    assert cache.read(key, load) is result
    assert len(calls) == 2
    assert cache.read(object(), load).value is not result.value


def test_column_sets_use_each_file_even_for_the_same_output(write_output):
    repo = write_output("dave_lai", ROWS)
    write_output("dave_lai", ROWS.replace("MRS", "other"), site="SiteB")
    data = read_dave(repo, "dave_lai", ["SiteA", "SiteB"])
    assert column_sets(data, ("repo", "site", "output")) == ([], ["MRS", "other"])
    assert "Daily Patch-level Leaf Area Index" in output_choices(["dave_lai"])["LAI"]["dave_lai"]
    assert output_choices(["custom"]) == {"Other outputs": {"custom": "custom"}}


def test_generated_code_reproduces_selected_columns_and_wider_freshness(write_output):
    repo = write_output("dave_lai", ROWS, repo="site's repository")
    write_output("dave_alai", ROWS, repo=repo.name)
    out = repo / "benchmarks/ozflux/SiteA/out"
    newer = (out / "dave_alai.out").stat().st_mtime
    os.utime(out / "dave_lai.out", (newer - 20, newer - 20))
    snapshot = _scan((str(repo),), ("SiteA",), 30)
    outputs = ("dave_lai",)
    selected = _read_selection(snapshot, outputs, 30)
    code = _plot_code(snapshot, outputs, PlotOptions(("MRS",), False, ("site",), "patch"), 30)
    namespace = {}
    exec(code.removesuffix("plot.show()"), namespace)
    assert namespace["plot"].data["value"].tolist() == selected["value"].tolist()


def test_header_only_file_cannot_hide_missing_data_in_a_comparison(write_output):
    repo = write_output("dave_lai", ROWS)
    write_output("dave_lai", "Year MRS\n", site="SiteB")
    snapshot = _scan((str(repo),), ("SiteA", "SiteB"), 10)
    with pytest.raises(ValueError, match="contain no data rows"):
        _read_selection(snapshot, ("dave_lai",), 10)


def test_shiny_app_returns_an_app_with_preselected_sources(write_output):
    repo = write_output("dave_lai", ROWS)
    assert isinstance(dave_shiny({"Baseline": repo}, refresh_interval=0), App)
