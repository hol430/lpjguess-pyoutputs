import pandas
from collections.abc import Sequence
from pathlib import Path

# Stale threshold in seconds. Output files are considered stale if their mtime
# is more than this many seconds older than the most recent output file in the
# same directory.
_STALE_THRESHOLD = 10 # seconds

def _ozflux_dir(repo: Path) -> Path:
    return repo / "benchmarks" / "ozflux"

def _is_repository(path: Path) -> bool:
    settings = _ozflux_dir(path) / "settings.ins"
    return settings.exists()

def _validate_repos(repos: str | Sequence[str]) -> list[Path]:
    """
    Validates that the given paths are valid repositories.

    Args:
        repos (str | Sequence[str]): The paths to the repositories to validate.

    Returns:
        list[Path]: The validated repository paths as Path objects.

    Raises:
        ValueError: If any of the given paths are not valid repositories.
    """
    # If repos is a single string, convert it to a list of strings.
    if isinstance(repos, str):
        repos = [repos]

    paths = [Path(repo) for repo in repos]
    for path in paths:
        if not _is_repository(path):
            raise ValueError(f"{path} is not a valid repository.")
    return paths

def _stale(out_dir: Path, output: str) -> bool:
    # Get the mtime of the most recent file in the out_dir
    most_recent_mtime = max(f.stat().st_mtime for f in out_dir.glob("*.out"))
    # Get the mtime of the output file
    output_file = out_dir / output

    return output_file.stat().st_mtime < most_recent_mtime - _STALE_THRESHOLD

def _stem(output: str) -> str:
    # TODO: if given file_X resolve that to the mapped output file name in the
    # instruction file.
    if output.startswith("file_"):
        output = output[len("file_"):]

    if output.endswith(".out"):
        output = output[:-len(".out")]

    return output

def _get_output_path(repo: Path, output: str, site: str) -> Path:
    site_dir = _ozflux_dir(repo) / site
    if not site_dir.exists():
        raise ValueError(f"Site directory {site_dir} does not exist in repository {repo}.")

    out_dir = site_dir / "out" # fixme: read out dir from instruction file

    # Remove optional "file_" prefix and ".out" suffix from the output name.

    output = f"{_stem(output)}.out"

    if _stale(out_dir, output):
        raise ValueError(f"Output file {output} is stale in repository {repo} for site {site}.")

    return out_dir / output

def _dimensions(df: pandas.DataFrame) -> list[str]:
    """
    Returns the list of dimension columns in the given DataFrame. Dimension columns are those that are not data columns.
    """
    dim_columns = [ "Lon", "Lat", "Date", "Year", "Day", "timestep", "layer",
                    "stand", "patch", "indiv"]
    return [col for col in df.columns if col in dim_columns]

def _normalise(df: pandas.DataFrame) -> pandas.DataFrame:
    """
    Conver the given DataFrame to a standard format. This pivots on all data
    columns into a "long" format, and creates a Date column (from
    year/day/timestep).
    """
    if "Year" in df.columns and "Day" in df.columns and "timestep" in df.columns:
        nsteps_day = df["timestep"].max() + 1
        timestep_hours = 24 / nsteps_day
        df["Date"] = pandas.to_datetime(
            df["Year"].astype(str) + "-" + (df["Day"] + 1).astype(str) + "-" + (df["timestep"] * timestep_hours).astype(str),
            format="%Y-%j-%H")
        df = df.drop(columns=["Year", "Day", "timestep"])
    elif "Year" in df.columns and "Day" in df.columns:
        df["Date"] = pandas.to_datetime(
            df["Year"].astype(str) + "-" + (df["Day"] + 1).astype(str),
            format="%Y-%j")
        df = df.drop(columns=["Year", "Day"])
    elif "Year" in df.columns:
        df["Date"] = pandas.to_datetime(
            df["Year"].astype(str) + "-365",
            format="%Y-%j")
        df = df.drop(columns=["Year"])

    # Pivot on all data columns into a "long" format.
    dim_columns = _dimensions(df)
    data_columns = [col for col in df.columns if col not in dim_columns]
    df = df.melt(id_vars=dim_columns, value_vars=data_columns,
                 var_name="variable", value_name="value")
    return df

def read_dave(repos: str | Sequence[str],
              outputs: str | Sequence[str],
              sites: str | Sequence[str]) -> pandas.DataFrame:
    """
    Reads simulation outputs from the given repositories and returns them as a pandas DataFrame.

    Args:
        repos (str | Sequence[str]): The paths to the repositories containing the simulation outputs.
        outputs (str | Sequence[str]): The names of the output files to read from each repository.
        sites (str | Sequence[str]): The sites for which to read the simulation outputs.

    Returns:
        pandas.DataFrame: A DataFrame containing the combined simulation outputs.
    """
    paths = _validate_repos(repos)

    # Convert scalar inputs to lists.
    if isinstance(outputs, str):
        outputs = [outputs]
    if isinstance(sites, str):
        sites = [sites]

    dt = pandas.DataFrame()
    for output in outputs:
        for repo in paths:
            for site in sites:
                site_path = _get_output_path(repo, output, site)
                _dt = pandas.read_table(site_path, sep = r"\s+")
                _dt = _normalise(_dt)

                _dt["repo"] = repo.__str__()
                _dt["site"] = site
                _dt["output"] = _stem(output)
                dt = pandas.concat([dt, _dt], ignore_index=True)
    return dt
