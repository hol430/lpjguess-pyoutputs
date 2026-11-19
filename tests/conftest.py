from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")


@pytest.fixture
def write_output(tmp_path):
    """Write a small model output and return its DAVE repository path."""
    def write(output: str, contents: str, site: str = "SiteA", repo: str = "dave") -> Path:
        root = tmp_path / repo
        ozflux = root / "benchmarks" / "ozflux"
        out = ozflux / site / "out"
        out.mkdir(parents=True, exist_ok=True)
        (ozflux / "settings.ins").touch()
        (out / f"{output}.out").write_text(contents, encoding="utf-8")
        return root

    return write
