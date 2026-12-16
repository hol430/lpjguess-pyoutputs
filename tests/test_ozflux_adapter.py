import gzip

import pandas as pd
import pytest

from lpjguess.output import ObservationRegistry, OutputMetadata, read_dave
from lpjguess.output._explorer import comparison_metrics, output_choices
from lpjguess.output.adapters.ozflux import GRIDCELL_METADATA, load_observation, register_observations
from lpjguess.output.plot import _prepare_plot


def write_csv(data_dir, filename, rows):
    path = data_dir / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.write(rows)


@pytest.mark.parametrize("metadata", [None, GRIDCELL_METADATA])
def test_default_carbon_bindings_load_selected_files_and_convert_units(tmp_path, write_output, metadata):
    data_dir = tmp_path / "data"
    write_csv(data_dir, "flux/gpp_solo.csv.gz", "site,date,gpp_solo\nSiteA,2024-01-02,4.5\n")
    write_csv(data_dir, "gosif/gosif_gpp.csv.gz", "site,date,gpp\nSiteA,2024-01-03,8\n")
    repo = write_output("dgpp", "Year Day Total\n2024 0 0.003\n")

    observations = register_observations(ObservationRegistry(), data_dir)
    data = read_dave(repo, "dgpp", "SiteA", observations=observations, metadata=metadata)
    observed = data.loc[data["source_kind"] == "observation"].set_index("observation_id")
    assert observed["value"].to_dict() == pytest.approx({"flux-gpp": 0.0045, "gosif-gpp": 0.008})
    assert observed["units"].eq("kgC/m2/day").all()


def test_tree_structure_matches_inventory_statistics_and_visits(tmp_path, write_output):
    write_csv(tmp_path, "inventory/ba.csv.gz", "site,date,ba\nSiteA,2024-01-01,18\n")
    write_csv(tmp_path, "inventory/height.csv.gz",
              "site,date,height,height_90p\nSiteA,2024-01-01,12,20\nSiteA,2024-01-01,13,22\n")
    write_csv(tmp_path, "inventory/diameter.csv.gz",
              "site,date,diameter,diameter_90p\nSiteA,2024-01-01,0.28,0.4\n")
    repo = write_output("tree_structure",
                        "Year Day density basal_area height_mean height_p90 diam_mean diam_qmd diam_p90\n"
                        "2024 0 300 19 14 21 0.25 0.29 0.42\n")
    observations = register_observations(ObservationRegistry(), tmp_path)
    choices = output_choices(["tree_structure"], observations)
    assert "observations registered" in choices["Tree Structure"]["tree_structure"]

    data = read_dave(repo, "file_tree_structure", "SiteA", observations=observations)
    model = data.loc[data["source_kind"] == "model"].set_index("variable")
    assert model["units"].to_dict() == {
        "density": "stems/ha", "basal_area": "m2/ha", "height_mean": "m", "height_p90": "m",
        "diam_mean": "m", "diam_qmd": "m", "diam_p90": "m",
    }
    measured = data.loc[data["source_kind"] == "observation"].set_index("observation_id")
    assert measured["variable"].to_dict() == {
        "inventory-ba": "basal_area",
        "inventory-height": "height_mean", "inventory-height-repeat": "height_mean",
        "inventory-height-90p": "height_p90", "inventory-height-90p-repeat": "height_p90",
        "inventory-diameter": "diam_qmd", "inventory-diameter-90p": "diam_p90",
    }
    assert measured["temporal_resolution"].eq("irregular").all()
    scores = comparison_metrics(_prepare_plot(data, None, False, ("site", "column"), "column"))
    rmse = scores.set_index("Observation")["RMSE"]
    assert rmse[measured.at["inventory-diameter", "observation_label"]] == pytest.approx(0.01)
    assert rmse[measured.at["inventory-height", "observation_label"]] == 2
    assert rmse[measured.at["inventory-height-repeat", "observation_label"]] == 1
    assert len(scores) == 7
    assert comparison_metrics(_prepare_plot(data, "diam_mean", False, "site", "column")).empty


def test_partial_inventory_matches_only_available_sites_and_files(tmp_path, write_output):
    write_csv(tmp_path, "inventory/ba.csv.gz", "site,date,ba\nWarra,2024-01-01,21\nSiteC,2024-01-01,7\n")
    rows = "Year Day basal_area height_mean diam_qmd\n2024 0 19 14 0.29\n"
    repo = write_output("tree_structure", rows, "CumberlandPlain")
    write_output("tree_structure", rows, "Warra")
    observations = register_observations(ObservationRegistry(), tmp_path)
    data = read_dave(repo, "tree_structure", ["CumberlandPlain", "Warra"], observations=observations)
    scores = comparison_metrics(_prepare_plot(data, None, False, ("site", "column"), "column"))
    assert scores[["Site", "Matched dates", "RMSE"]].values.tolist() == [["Warra", 1, 2.0]]


def test_daily_et_matches_only_total_and_respects_binding_opt_out(tmp_path, write_output):
    write_csv(tmp_path, "flux/et.csv.gz", "site,date,et\nSiteA,2024-01-01,3\nSiteA,2024-01-02,4\n")
    repo = write_output("et", "Year Day evap transp intercep total\n2024 0 1 2 0 3\n2024 1 1 2 1 4\n")
    observations = register_observations(ObservationRegistry(), tmp_path, sources="flux-et")
    data = read_dave(repo, "et.out", "SiteA", observations=observations)
    scores = comparison_metrics(_prepare_plot(data, None, False, "site", "column"))
    assert scores[["Column", "Matched dates", "RMSE"]].values.tolist() == [["total (mm)", 2, 0.0]]

    unbound = register_observations(ObservationRegistry(), tmp_path, bind_defaults=False)
    assert read_dave(repo, "et", "SiteA", observations=unbound)["source_kind"].eq("model").all()


@pytest.mark.parametrize("products", [("modis",), ("tern",), ("modis", "tern")])
def test_daily_lai_compares_available_references_separately(tmp_path, write_output, products):
    expected = {}
    if "modis" in products:
        write_csv(tmp_path, "OzFlux-sites-LAI-MYD15A2H-006-results.csv.gz", "site,date,lai\nSiteA,2024-01-01,1\n")
        expected["modis-lai"] = 1
    if "tern" in products:
        write_csv(tmp_path, "TERNlai_ozflux.csv.gz",
                  "site,Date,PAI,method\nSiteA,2024-01-01,2,dcp\nSiteA,2024-01-01,3,dhp\n")
        expected.update({"tern-pai-dcp": 2, "tern-pai-dhp": 3})

    repo = write_output("dlai", "Year Day MRS Total\n2024 0 1 4\n")
    observations = register_observations(ObservationRegistry(), tmp_path)
    data = read_dave(repo, "dlai", "SiteA", observations=observations)
    measured = data.loc[data["source_kind"] == "observation"].set_index("observation_id")
    assert measured["variable"].eq("Total").all()
    assert measured["value"].to_dict() == expected
    scores = comparison_metrics(_prepare_plot(data, "Total", False, "site", "column"))
    assert scores.set_index("Observation")["RMSE"].to_dict() == {
        measured.loc[source, "observation_label"]: 4 - value for source, value in expected.items()
    }


def test_csv_formats_keep_annual_dates_methods_and_distinct_inventory_readings(tmp_path):
    write_csv(tmp_path, "flux/aet.csv.gz", "site,date,aet\nSiteA,2024,200\n")
    write_csv(tmp_path, "TERNlai_ozflux.csv.gz",
              "site,Date,PAI,method\nSiteA,2024-02-03,0.5,dcp\nSiteA,2024-02-03,0.6,dhp\n")
    write_csv(tmp_path, "inventory/height.csv.gz",
              "site,date,height,height_90p\nSiteA,2024-02-03,5,8\nSiteA,2024-02-03,5,8\nSiteA,2024-02-03,6,9\n")

    assert load_observation("flux-aet", tmp_path)["Date"].tolist() == [pd.Timestamp("2024-12-31")]
    assert load_observation("tern-pai-dcp", tmp_path)["value"].tolist() == [0.5]
    assert load_observation("tern-pai-dhp", tmp_path)["value"].tolist() == [0.6]
    assert load_observation("inventory-height-90p", tmp_path)["value"].tolist() == [8]
    assert load_observation("inventory-height-90p-repeat", tmp_path)["value"].tolist() == [9]


def test_smips_source_with_confirmed_units_can_bind_to_a_custom_output(tmp_path, write_output):
    data_dir = tmp_path / "data"
    write_csv(data_dir, "smips/sw.csv.gz", "site,date,totalbucket\nSiteA,2024-01-01,100\n")
    observations = ObservationRegistry()
    with pytest.raises(ValueError, match="source_units.*smips-sw"):
        register_observations(observations, data_dir, sources="smips-sw")

    register_observations(observations, data_dir, sources="smips-sw", source_units={"smips-sw": "mm"})
    observations.bind("smips-sw", output="gridcell_sw", column="total")
    repo = write_output("gridcell_sw", "Year Day total\n2024 0 112\n")
    metadata = {"gridcell_sw": OutputMetadata("Soil water", units="mm", aggregation_level="gridcell",
                                                temporal_resolution="daily")}
    data = read_dave(repo, "gridcell_sw", "SiteA", observations=observations, metadata=metadata)
    assert data.loc[data["source_kind"] == "observation", "value"].tolist() == [100]
