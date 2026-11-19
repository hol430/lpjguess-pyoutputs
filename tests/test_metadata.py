from pathlib import Path

import pytest

from lpjguess.output.metadata import OutputMetadata, get_output_metadata


@pytest.mark.parametrize("output", ["dave_lai", "file_dave_lai", Path("out/dave_lai.out")])
def test_lookup_accepts_output_names_and_filenames(output):
    entry = get_output_metadata(output)
    assert entry.name == "LAI"
    assert entry.description == "Leaf Area Index"
    assert entry.aggregation_level == "patch"
    assert entry.temporal_resolution == "daily"
    assert entry.units_for("arbitrary_PFT") == "m2/m2"


def test_registry_preserves_column_units_and_special_labels():
    soil = get_output_metadata("dave_soil_state")
    assert soil.units_for("wmass") == "mm"
    assert soil.units_for("temp") == "°C"
    assert soil.units_for("unknown") == soil.units
    assert get_output_metadata("dave_soil_psi_layer").label_for("soil_psi0") == "Layer 1"
    monthly = get_output_metadata("mlai")
    assert monthly.temporal_resolution == "monthly"
    assert monthly.units_for("Feb") == monthly.units
    assert monthly.label_for("monthly") == monthly.name
    assert get_output_metadata("not_a_model_output") is None


def test_custom_metadata_supports_default_and_per_column_units():
    entry = OutputMetadata("Water", units="mm", column_units={"runoff": "mm/day"},
                           column_labeller=str.upper)
    assert entry.units_for("storage") == "mm"
    assert entry.units_for("runoff") == "mm/day"
    assert entry.label_for("runoff") == "RUNOFF"
