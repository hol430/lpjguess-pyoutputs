import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path

import pandas as pd
import pytest
from shiny import App

from lpjguess.output import ObservationRegistry, dave_shiny, read_dave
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


def test_inventory_includes_outputs_available_at_any_selected_site(write_output, monkeypatch):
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
    assert current.outputs == ("custom", "dave_lai")
    assert {record.output: record.status for repo, site, record in current.files
            if (repo, site) == (str(first), "A")} == {
        "custom": "Available", "dave_lai": "Available", "empty": "Empty",
        "old": "Stale", "unreadable": "Unreadable",
    }
    assert "dave_lai" not in _scan((str(first),), ("A",), 9).outputs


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


def test_read_selection_and_generated_code_skip_unavailable_sites(write_output):
    repo = write_output("dave_lai", ROWS)
    write_output("dave_lai", "Year MRS\n", site="SiteB")
    write_output("dave_alai", ROWS, site="SiteC")
    snapshot = _scan((str(repo),), ("SiteA", "SiteB", "SiteC"), 10)
    with pytest.warns(UserWarning, match=r"SiteB/dave_lai \(No data rows\).*SiteC/dave_lai \(Missing\)"):
        data = _read_selection(snapshot, ("dave_lai",), 10)
    assert data["site"].unique().tolist() == ["SiteA"]
    code = _plot_code(snapshot, ("dave_lai",), PlotOptions(("MRS",), False, ("site",), "patch"), 10)
    namespace = {}
    with pytest.warns(UserWarning, match="SiteB/dave_lai"):
        exec(code.removesuffix("plot.show()"), namespace)
    assert namespace["plot"].data["site"].unique().tolist() == ["SiteA"]


def test_shiny_app_returns_an_app_with_preselected_sources(write_output):
    repo = write_output("dave_lai", ROWS)
    assert isinstance(dave_shiny({"Baseline": repo}, refresh_interval=0), App)


@asynccontextmanager
async def shiny_session(app):
    """Drive Shiny's WebSocket in process without a browser or a listening port."""
    scope = {"type": "websocket", "scheme": "ws", "path": "/websocket/", "root_path": "",
             "query_string": b"", "headers": [(b"host", b"testserver")], "subprotocols": []}
    incoming, outgoing = asyncio.Queue(), asyncio.Queue()
    await incoming.put({"type": "websocket.connect"})
    task = asyncio.create_task(app(scope, incoming.get, outgoing.put))

    async def update(data, method="update"):
        await incoming.put({"type": "websocket.receive", "text": json.dumps({"method": method, "data": data})})
        while True:
            event = await asyncio.wait_for(outgoing.get(), 5)
            reply = json.loads(event["text"])
            assert not reply.get("errors"), reply
            if "values" in reply:
                return reply["values"]

    try:
        assert (await asyncio.wait_for(outgoing.get(), 5))["type"] == "websocket.accept"
        yield update
    finally:
        await incoming.put({"type": "websocket.disconnect", "code": 1000})
        await asyncio.wait_for(task, 5)


def test_explorer_replaces_adds_and_removes_comparisons(write_output):
    for site in ("AdelaideRiver", "CumberlandPlain", "Warra"):
        repo = write_output("dave_lai", ROWS, site=site)
    write_output("dlai", "Year Day Total\n2024 0 1\n2024 1 2\n", site="CumberlandPlain")
    observations = ObservationRegistry()
    observations.register("measured", quantity="lai", units="m2/m2", temporal_resolution="daily",
                          data=pd.DataFrame({"site": "CumberlandPlain", "Date": ["2024-01-01", "2024-01-02"],
                                             "value": [1, 2]}))
    observations.bind("measured", output="dlai", column="Total")
    app = dave_shiny(repo, refresh_interval=0, observations=observations)
    assert "Observation style" not in dave_shiny(repo).ui["html"]
    assert "Observation style" in app.ui["html"]

    async def exercise():
        async with shiny_session(app) as update:
            initial = await update({
                "sources": [str(repo)], "refresh:shiny.action": 0, "add_sources:shiny.action": 0,
                "column_mode": "common", "columns": [], "facet": ["site", "output"],
                "colour": "column", "yaxis": "auto", ".clientdata_output_sites-rows_hidden": False,
                ".clientdata_output_outputs-rows_hidden": False, ".clientdata_output_code_hidden": False,
                "observation_style": "auto", ".clientdata_output_metrics_hidden": False,
            }, "init")
            assert "sites=['CumberlandPlain']" in initial["code"]
            assert "outputs=['dave_lai']" in initial["code"]
            assert "multiple" not in initial["sites-rows"]["html"]
            replaced = await update({"outputs-choice_0": "dlai"})
            assert "outputs=['dlai']" in replaced["code"]
            assert "Observation comparison" in replaced["metrics"]["html"]
            styled = await update({"observation_style": "both"})
            assert "observation_style='both'" in styled["code"] and "metrics" not in styled
            draft = await update({"sites-add:shiny.action": 1})
            assert "code" not in draft and "Choose site" in draft["sites-rows"]["html"]
            assert draft["sites-rows"]["html"].count('value="CumberlandPlain"') == 1
            added = await update({"sites-choice_1": "Warra"})
            assert "sites=['CumberlandPlain', 'Warra']" in added["code"]
            assert "outputs=['dlai']" in added["code"]
            await update({"outputs-add:shiny.action": 1})
            cancelled = await update({"outputs-remove_1:shiny.action": 1})
            assert "code" not in cancelled and "Choose output" not in cancelled["outputs-rows"]["html"]
            await update({"outputs-add:shiny.action": 2})
            added = await update({"outputs-choice_2": "dave_lai"})
            assert "outputs=['dlai', 'dave_lai']" in added["code"]
            removed = await update({"sites-remove_0:shiny.action": 1})
            assert "sites=['Warra']" in removed["code"] and "outputs=['dlai', 'dave_lai']" in removed["code"]
            removed = await update({"outputs-remove_0:shiny.action": 1})
            assert "outputs=['dave_lai']" in removed["code"]
            assert "Remove output" not in removed["outputs-rows"]["html"]

    asyncio.run(exercise())
