"""Read LPJ-GUESS DAVE simulation outputs."""

from collections.abc import Mapping, Sequence
from math import isfinite
from pathlib import Path
from warnings import warn

import pandas

from ._inventory import scan_outputs
from .metadata import OutputMetadata, _MONTHS
from .observations import ObservationRegistry, _append_observations

RepoPath = str | Path

# Stale threshold in seconds. Output files are considered stale if their mtime
# is more than this many seconds older than the most recent output file in the
# same directory.
_STALE_THRESHOLD = 10


def _nonnegative(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a non-negative finite number")

def _ozflux_dir(repo: Path) -> Path:
    return repo / "benchmarks" / "ozflux"

def _is_repository(path: Path) -> bool:
    settings = _ozflux_dir(path) / "settings.ins"
    return settings.exists()

def _validate_repos(repos: RepoPath | Sequence[RepoPath]) -> list[Path]:
    """
    Validates that the given paths are valid repositories.

    Args:
        repos: One or more paths to the repositories to validate.

    Returns:
        list[Path]: The validated repository paths as Path objects.

    Raises:
        ValueError: If any of the given paths are not valid repositories.
    """
    if isinstance(repos, (str, Path)):
        repos = [repos]

    paths = [Path(repo).resolve() for repo in repos]
    for path in paths:
        if not path.is_dir():
            raise ValueError(f"Repository does not exist: {path}")
        if not _is_repository(path):
            raise ValueError(f"Repository is missing settings.ins: {path}")
    return paths

def _stem(output: str) -> str:
    # TODO: if given file_X resolve that to the mapped output file name in the
    # instruction file.
    if output.startswith("file_"):
        output = output[len("file_"):]

    if output.endswith(".out"):
        output = output[:-len(".out")]

    return output

def _get_output_path(repo: Path, output: str, site: str, stale_threshold_secs: float) -> Path:
    out_dir = _ozflux_dir(repo) / site / "out"  # TODO: read from instruction file
    if not out_dir.is_dir():
        raise ValueError(f"Site is missing output directory: {out_dir}")

    # Remove optional "file_" prefix and ".out" suffix from the output name.

    output = f"{_stem(output)}.out"
    output_path = out_dir / output
    if not output_path.is_file():
        raise FileNotFoundError(f"Output file does not exist: {output_path}")

    newest_ns = max(f.stat().st_mtime_ns for f in out_dir.glob("*.out") if f.is_file())
    if newest_ns - output_path.stat().st_mtime_ns > stale_threshold_secs * 1e9:
        raise ValueError(f"Output file {output} is stale in repository {repo} for site {site}.")

    return output_path

def _dimensions(df: pandas.DataFrame) -> list[str]:
    """
    Returns the list of dimension columns in the given DataFrame. Dimension columns are those that are not data columns.
    """
    dim_columns = {"Lon", "Lat", "Date", "Year", "Day", "timestep", "layer",
                   "stand", "patch", "pft", "indiv", "depth_top", "depth_bottom"}
    return [col for col in df.columns if col in dim_columns]

def _normalise(df: pandas.DataFrame) -> pandas.DataFrame:
    """
    Put measurements in long form and derive Date from the time columns.
    """
    if "Year" in df:
        time_columns = ["Year"]
        years = df["Year"].astype(str)
        if "Day" in df:
            dates = pandas.to_datetime(years, format="%Y")
            dates += pandas.to_timedelta(df["Day"], unit="D")
            time_columns.append("Day")
            if "timestep" in df:
                dates += pandas.to_timedelta(df["timestep"], unit="h")
                time_columns.append("timestep")
        else:
            dates = pandas.to_datetime(years + "-12-31", format="%Y-%m-%d")
        df = df.drop(columns=time_columns).assign(Date=dates)
    elif "Date" not in df:
        raise ValueError(f"Cannot calculate date from columns: {', '.join(df.columns)}")
    else:
        df = df.assign(Date=pandas.to_datetime(df["Date"]))

    # Pivot on all data columns into a "long" format.
    dim_columns = _dimensions(df)
    data_columns = [col for col in df.columns if col not in dim_columns]
    df = df.melt(id_vars=dim_columns, value_vars=data_columns,
                 var_name="variable", value_name="value")
    return df


def _long_output(data: pandas.DataFrame) -> pandas.DataFrame:
    if "Year" not in data or "Day" in data or not all(month in data for month in _MONTHS):
        return _normalise(data)
    identity = _dimensions(data)
    monthly = data.melt(id_vars=identity, value_vars=list(_MONTHS), var_name="_month", value_name="value")
    month_number = monthly.pop("_month").map({month: f"{i:02}-01" for i, month in enumerate(_MONTHS, 1)})
    dates = pandas.to_datetime(monthly.pop("Year").astype(str) + "-" + month_number, format="%Y-%m-%d")
    monthly = monthly.assign(Date=dates, variable="monthly")
    extra = [column for column in data if column not in identity and column not in _MONTHS]
    if extra:
        annual = _normalise(data[[*identity, *extra]])
        monthly = pandas.concat([monthly, annual], ignore_index=True)
    return monthly


def read_dave(repos: RepoPath | Sequence[RepoPath],
              outputs: str | Sequence[str],
              sites: str | Sequence[str], *,
              stale_threshold_secs: float = _STALE_THRESHOLD,
              missing: str = "error",
              observations: ObservationRegistry | None = None,
              metadata: Mapping[str, OutputMetadata] | None = None) -> pandas.DataFrame:
    """
    Reads simulation outputs from the given repositories and returns them as a pandas DataFrame.

    Args:
        repos: One or more paths to repositories containing the simulation outputs.
        outputs (str | Sequence[str]): The names of the output files to read from each repository.
        sites (str | Sequence[str]): The sites for which to read the simulation outputs.
        stale_threshold_secs: Maximum age relative to the newest output in the site directory.
        missing: Set to "warn" or "ignore" to skip unavailable files and files with no data rows.
        observations: Registry of optional gridcell observations matched by site and bound column.
        metadata: Output metadata overrides used to validate observation bindings.

    Returns:
        pandas.DataFrame: A DataFrame containing the combined simulation outputs.
    """
    _nonnegative(stale_threshold_secs, "stale_threshold_secs")
    if missing not in ("error", "warn", "ignore"):
        raise ValueError("missing must be 'error', 'warn', or 'ignore'")
    paths = _validate_repos(repos)

    # Convert scalar inputs to lists.
    if isinstance(outputs, str):
        outputs = [outputs]
    if isinstance(sites, str):
        sites = [sites]

    skip_unavailable = missing != "error"
    inventory = {
        (repo, site): {file.output: file for file in scan_outputs(_ozflux_dir(repo) / site / "out",
                                                                 stale_threshold_secs)}
        for repo in paths for site in sites
    } if skip_unavailable else {}
    frames, skipped = [], []
    for output in outputs:
        name = _stem(output)
        monthly = observations is not None and observations._targets_monthly_series(output)
        normalise = _long_output if monthly else _normalise
        for repo in paths:
            for site in sites:
                target = f"{repo.name}/{site}/{name}"
                if skip_unavailable:
                    file = inventory[repo, site].get(name)
                    if file is None or file.status != "Available":
                        skipped.append(f"{target} ({file.status if file else 'Missing'})")
                        continue
                    site_path = file.path
                else:
                    site_path = _get_output_path(repo, output, site, stale_threshold_secs)
                try:
                    frame = pandas.read_table(site_path, sep=r"\s+")
                except (FileNotFoundError, PermissionError, pandas.errors.EmptyDataError):
                    if not skip_unavailable:
                        raise
                    skipped.append(f"{target} (Unavailable)")
                    continue
                if skip_unavailable and frame.empty:
                    skipped.append(f"{target} (No data rows)")
                    continue
                data = normalise(frame)
                if skip_unavailable and data.empty:
                    skipped.append(f"{target} (No measurement rows)")
                    continue
                frames.append(data.assign(repo=str(repo), site=site, output=name))
    populated = [frame for frame in frames if not frame.empty]
    if missing == "warn" and skipped:
        warn(f"Skipped {', '.join(skipped)}.", stacklevel=2)
    if skip_unavailable and not populated:
        raise ValueError("No selected output files contain available data.")
    if populated:
        result = pandas.concat(populated, ignore_index=True)
        extra_columns = [column for frame in frames for column in frame.columns if column not in result]
        if extra_columns:
            result = result.reindex(columns=[*result.columns, *dict.fromkeys(extra_columns)])
    else:
        result = frames[0] if frames else pandas.DataFrame()
    return _append_observations(result, observations, metadata) if observations is not None else result
