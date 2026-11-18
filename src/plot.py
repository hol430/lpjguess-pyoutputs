from plotnine import ggplot, geom_line, facet_wrap, theme_bw, theme, aes, labs, element_blank
from collections.abc import Sequence
from read import read_dave
from pathlib import Path

def _validate_faceting(facet_by: Sequence[str],
                       available: Sequence[str]) -> list[str]:
    res = [fb.replace("column", "variable") for fb in facet_by]
    for fb in res:
        if fb not in available:
            raise ValueError(f"Invalid facet_by value: {fb}. Available columns: {available}")
    return res

def plot_dave(repos: str | Sequence[str],
              outputs: str | Sequence[str],
              sites: str | Sequence[str],
              columns: list[str] = [],
              common_yaxis: bool = True,
              facet_by: list[str] = ["site", "output"],
              colour_by: str = "column") -> ggplot:
    dt = read_dave(repos, outputs, sites)

    if len(columns) == 0:
        columns = [col for col in dt["variable"].unique()]

    # Colour/facet: replace 'column' (user facing name) with 'variable'
    # (internal name) if specified
    if colour_by == "column":
        colour_by = "variable"

    facet_by = _validate_faceting(facet_by, list(dt.columns))

    need_repo = colour_by == "repo" or "repo" in facet_by

    # Use basename of repo if all repos have distinct basenames.
    if need_repo:
        unique_repos = dt["repo"].unique()
        if len(unique_repos) > 1:
            dct = {repo: Path(repo).name for repo in unique_repos}
            if len(set(dct.values())) == len(unique_repos):
                # All repos have disctinct basenames, so use those instead of full paths.
                dt["repo"] = dt["repo"].apply(lambda x: Path(x).name)

    # TODO:
    # - Metadata (encode output file names, units, etc)
    # - 
    dt = dt[dt["variable"].isin(columns)]
    return (
        ggplot(dt, aes(x="Date", y="value", colour=colour_by))
        + geom_line()
        + facet_wrap(facet_by, scales="free_y" if not common_yaxis else "fixed")
        + labs(x="Date", y="Value", colour=colour_by)
        + theme_bw()
        + theme(legend_position="bottom", legend_title=element_blank())
    )
