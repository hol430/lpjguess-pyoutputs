import os

import pandas as pd
import pytest

from lpjguess.output import read_dave


@pytest.mark.parametrize(("rows", "dates"), [
    ("Year MRS\n2023 1\n2024 2\n", ["2023-12-31", "2024-12-31"]),
    ("Year Day MRS\n2024 59 1\n2024 365 2\n", ["2024-02-29", "2024-12-31"]),
    ("Year Day timestep MRS\n2024 0 0 1\n2024 0 12 2\n",
     ["2024-01-01 00:00", "2024-01-01 12:00"]),
    ("Date MRS\n2024-01-01 1\n2024-01-02 2\n", ["2024-01-01", "2024-01-02"]),
])
def test_read_normalises_timestamps(write_output, rows, dates):
    repo = write_output("dave_lai", rows)
    data = read_dave(repo, "file_dave_lai.out", "SiteA")
    assert data["Date"].tolist() == pd.to_datetime(dates).tolist()
    assert data["output"].tolist() == ["dave_lai", "dave_lai"]
    assert data["variable"].tolist() == ["MRS", "MRS"]
    assert data["value"].tolist() == [1, 2]


def test_read_preserves_model_dimensions_and_missing_values(write_output):
    repo = write_output(
        "dave_soil_state",
        "Lon Lat Year Day stand patch pft indiv layer depth_top depth_bottom wmass psi_mpa\n"
        "150 -33 2024 0 0 0 MRS 1 0 0 100 42 -1\n"
        "150 -33 2024 0 0 1 XYZ 2 1 100 350 NA -2\n",
    )
    write_output("dave_lai", "Year Day MRS\n2024 0 3\n")
    data = read_dave(str(repo), ("dave_soil_state", "dave_lai"), ("SiteA",))
    soil = data[data["output"] == "dave_soil_state"]
    assert set(soil["variable"]) == {"wmass", "psi_mpa"}
    water = soil[soil["variable"] == "wmass"].reset_index(drop=True)
    assert water[["Lon", "Lat", "stand", "patch", "pft", "indiv", "layer",
                  "depth_top", "depth_bottom"]].values.tolist() == [
        [150, -33, 0, 0, "MRS", 1, 0, 0, 100],
        [150, -33, 0, 1, "XYZ", 2, 1, 100, 350],
    ]
    assert water.loc[0, "value"] == 42
    assert pd.isna(water.loc[1, "value"])
    assert pd.isna(data.loc[data["output"] == "dave_lai", "depth_bottom"].item())


def test_read_combines_each_repository_site_and_output(write_output, monkeypatch):
    rows = "Year Day MRS\n2024 0 1\n"
    for repo in ("first", "second"):
        for site in ("SiteA", "SiteB"):
            for output in ("dave_lai", "dave_alai"):
                root = write_output(output, rows, site=site, repo=repo)
    monkeypatch.chdir(root.parent)
    data = read_dave(["first", root], ["dave_lai", "dave_alai"], ["SiteA", "SiteB"])
    assert len(data) == 8
    assert len(data[["repo", "output", "site"]].drop_duplicates()) == 8
    assert set(data["repo"]) == {str(root), str(root.parent / "first")}


def test_read_reports_missing_repository_directory_or_file(write_output, tmp_path):
    with pytest.raises(ValueError, match="Repository does not exist"):
        read_dave(tmp_path / "missing", "dave_lai", "SiteA")
    with pytest.raises(ValueError, match="missing settings.ins"):
        read_dave(tmp_path, "dave_lai", "SiteA")
    repo = write_output("dave_lai", "Year MRS\n2024 1\n")
    with pytest.raises(ValueError, match="missing output directory"):
        read_dave(repo, "dave_lai", "MissingSite")
    with pytest.raises(FileNotFoundError, match=r"Output file does not exist: .*missing\.out"):
        read_dave(repo, "missing", "SiteA")


def test_read_keeps_existing_stale_file_check(write_output):
    repo = write_output("dave_lai", "Year MRS\n2024 1\n")
    write_output("dave_alai", "Year MRS\n2024 1\n")
    out = repo / "benchmarks/ozflux/SiteA/out"
    old, new = out / "dave_lai.out", out / "dave_alai.out"
    mtime = new.stat().st_mtime
    os.utime(old, (mtime - 60, mtime - 60))
    with pytest.raises(ValueError, match="dave_lai.out is stale"):
        read_dave(repo, "dave_lai", "SiteA")


def test_read_reports_missing_time_columns(write_output):
    repo = write_output("dave_lai", "Lon Lat MRS\n150 -33 1\n")
    with pytest.raises(ValueError, match="Cannot calculate date from columns: Lon, Lat, MRS"):
        read_dave(repo, "dave_lai", "SiteA")
