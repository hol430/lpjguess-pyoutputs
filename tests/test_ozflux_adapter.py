import gzip

import pandas as pd
import pytest

from lpjguess.output import ObservationRegistry, OutputMetadata, read_dave
from lpjguess.output.adapters.ozflux import GRIDCELL_METADATA, load_observation, register_observations


def write_csv(data_dir, filename, rows):
    path = data_dir / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.write(rows)


def test_default_carbon_bindings_load_selected_files_and_convert_units(tmp_path, write_output):
    data_dir = tmp_path / "data"
    write_csv(data_dir, "flux/gpp_solo.csv.gz", "site,date,gpp_solo\nSiteA,2024-01-02,4.5\n")
    write_csv(data_dir, "gosif/gosif_gpp.csv.gz", "site,date,gpp\nSiteA,2024-01-03,8\n")
    repo = write_output("dgpp", "Year Day Total\n2024 0 0.003\n")

    observations = register_observations(ObservationRegistry(), data_dir)
    data = read_dave(repo, "dgpp", "SiteA", observations=observations, metadata=GRIDCELL_METADATA)
    observed = data.loc[data["source_kind"] == "observation"].set_index("observation_id")
    assert observed["value"].to_dict() == pytest.approx({"flux-gpp": 0.0045, "gosif-gpp": 0.008})
    assert observed["units"].eq("kgC/m2/day").all()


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
