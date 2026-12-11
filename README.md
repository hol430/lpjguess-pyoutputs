# LPJ-GUESS Output Analysis

This repository contains code for analyzing the output of LPJ-GUESS simulations
run from a DAVE repository, or from simulations generated/managed by the
LPJ-GUESS runner.

## Basic Plotting

`plot_dave` returns a plotnine timeseries plot. By default it plots the columns
shared by all selected outputs. Pass a column name or a sequence of names to
choose which columns to plot.

To plot outputs from a DAVE repository, use `plot_dave`:

```python
from lpjguess.output import plot_dave

plot_dave("path/to/dave", "dave_lai", "CumberlandPlain", columns="MRS").show()
```

This function accepts multiple repository paths, outputs, and sites. Use
`facet_by` and `colour_by` to control plot layout and colour.

To plot outputs from a runner experiment, use `plot_runner`:

```python
from lpjguess.output import plot_runner

plot_runner("/path/to/runner-output", "dave_lai", columns="MRS").show()
```

## Reading Data

Sometimes, the plotting functions are too simple, or don't quite produce the
kind of plot that you want. In this case, it's possible to read the data into a
pandas DataFrame and make your own plots. Use `read_dave` and `read_runner` to
achieve this.

```python
from lpjguess.output import read_dave
read_dave("path/to/dave", "dave_lai", "CumberlandPlain")
#         Lon    Lat  stand  patch       Date variable     value
#0     150.72 -33.62      0      0 2014-01-01      MRS  1.148427
#1     150.72 -33.62      0      0 2014-01-01    total  1.148427
#2     150.72 -33.62      0      0 2014-01-02      MRS  1.145941
#3     150.72 -33.62      0      0 2014-01-02    total  1.145941

from lpjguess.output import read_runner
read_runner("/path/to/runner-output", "dave_lai")
```

The DataFrame returned by `read_dave` is in a "long" format; each column in the
raw output file is represented by rows of variable/value pairs. This DataFrame
also contains additional columns not shown above: `repo`, `site`, and `output`.
These are necessary to distinguish between outputs from different repositories,
sites, and outputs.

The DataFrame returned by `read_runner` is similar, but contains additional
columns for the parameter values used in the simulation. The parameter columns
are named `param:<parameter_name>`, where `<parameter_name>` is the name of the
parameter in the runner's parameter file. For example, the parameter
`pft:MRS:sla` will be represented in the DataFrame as `param:pft:MRS:sla`.

## Comparing with observations

### Using the OzFlux site observations

Download the OzFlux site observation CSVs from hie-storage. Pass the path to
your downloaded data directory to the OzFlux adapter when you register the
observations.

```python
from lpjguess.output import ObservationRegistry, plot_dave
from lpjguess.output.adapters.ozflux import register_observations

observations = ObservationRegistry()
register_observations(observations, data_dir="/path/to/data")
plot_dave(
    "/path/to/dave", "dlai", "CumberlandPlain", columns="Total",
    observations=observations,
).show()
```

Default bindings use gridcell outputs for MODIS LAI (`dlai.Total`), OzFlux and
GOSIF GPP (`dgpp.Total`), OzFlux NEE (`dnee.NEE`), ecosystem respiration
(`dreco.Reco`), and live tree biomass (`agb_tree.total`). Enable the relevant
output in your model run. For `dgpp`, `dnee`, and `dreco`, import
`GRIDCELL_METADATA` from the adapter and pass `metadata=GRIDCELL_METADATA`.
The carbon adapters convert observations from grams to kilograms of carbon.

The adapter also covers TERN PAI, EucFACE soil water, OzFlux ET and forcing,
SMIPS, and the remaining inventory measurements. Import `SOURCE_IDS` to see
the full list. Pass `sources=` to register a subset, and use
`observations.bind(source_id, output=..., column=...)` to match a source to
your gridcell output. Set `bind_defaults=False` to supply all bindings
yourself. SMIPS ET (`smips-et`) and water storage (`smips-sw`) require
confirmed source units supplied as `source_units={source_id: unit}`.
`load_observation(source_id, data_dir)` reads a single CSV series into a
DataFrame for inspection. The adapter was verified against the data at
`daveanalysis` commit `c61ecb7`.

### Registering your own datasets

Create an `ObservationRegistry` for your measurements and bind each source to
the model output and column it can be compared with. Supply a DataFrame or a
function that reads your dataset and returns `site`, `Date`, and `value`
columns.

```python
import pandas as pd
from lpjguess.output import ObservationRegistry, dave_shiny, plot_dave, read_dave


def load_modis_lai():
    return pd.read_csv(
        "/path/to/datasets/OzFlux-sites-LAI-MYD15A2H-006-results.csv.gz",
        usecols=["site", "date", "lai"],
        parse_dates=["date"],
    ).rename(columns={"date": "Date", "lai": "value"})


observations = ObservationRegistry()
observations.register(
    "modis-lai", label="MODIS LAI (8-day)", quantity="lai",
    temporal_resolution="8-day", units="m2/m2", data=load_modis_lai,
)
observations.bind("modis-lai", output="dlai", column="Total", reference=True)

repo = "/path/to/dave"
data = read_dave(repo, "dlai", "CumberlandPlain", observations=observations)
plot_dave(repo, "dlai", "CumberlandPlain", columns="Total", observations=observations).show()
app = dave_shiny(repo, observations=observations)
```

Declare `daily`, `monthly`, or `annual` for measurements on those calendar
periods. Dates are aligned to midnight, the first day of the month, or the last
day of the year, respectively. Use `reference=True` for a product with a
different sampling resolution, as in the MODIS example. For month columns
(`Jan` through `Dec`), bind the `monthly` series and use `columns="monthly"`
when plotting. Prepare any required unit conversions or temporal aggregation
in the adapter. Matching uses the model column's declared units and logs a
warning if they are missing or differ from the observation units. Supply
`metadata=` to describe custom outputs or override their metadata.

When a registry is supplied, `source_kind` identifies model and observation
rows. Observation rows include `observation_id`, `observation_label`, `quantity`,
`temporal_resolution`, and `units`. Each observation appears once per bound
series even when multiple runs are shown. Plots show labelled markers in the
corresponding panels. Shiny includes observations in the plot and CSV export
and shows the same warnings in the browser. **Refresh files** also reruns the
observation readers.

For `read_runner`, `plot_runner`, and `runner_shiny`, also supply
`site_map={"CumberlandPlain": "CumberlandPlain"}` to map single-gridcell
instruction file names from `list_runner_jobs()` to observation site names.

## Explore repository outputs in Shiny

The `dave_shiny()` and `runner_shiny()` functions launch a Shiny app which
allows you to explore model outputs interactively.

```python
from lpjguess.output import dave_shiny

app = dave_shiny("/path/to/dave")
app.run(launch_browser=True)
```

The shiny app can be accessed through a web browser. With `launch_browser=True`,
your default web browser will automatically be used to open the app. Otherwise,
note the port number/address printed to the console and open it manually by
navigating to the corresponding URL. E.g. `http://localhost:8000`.

If you're working with outputs from the runner, use `runner_shiny()` instead:

```python
from lpjguess.output import runner_shiny
app = runner_shiny("/path/to/runner-output")
app.run(launch_browser=True)
```

## Run the Shiny app from Jupyter

Jupyter's Python kernel already runs an asyncio event loop. `app.run()` tries
to start another one and raises `RuntimeError`. To run the explorer alongside
the notebook, start Uvicorn's async server as a background task.

```python
import asyncio
import uvicorn
from lpjguess.output import dave_shiny

app = dave_shiny("/path/to/dave")
server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8765))
shiny_task = asyncio.create_task(server.serve())
```

Open <http://127.0.0.1:8765> once Uvicorn reports that it has started. Stop the
server in another cell before running the launch cell again.

```python
server.should_exit = True
await shiny_task
```

### Read and explore runner experiments

When working with runner outputs, the primary input to this package is the
runner's output directory. A runner output directory should contain
`index.toml`. This package can discover the generated simulations and their
outputs, and exposes functions to read and plot them.

```python
from lpjguess.output import list_runner_jobs, plot_runner, read_runner, runner_parameters, runner_shiny

directory = "/path/to/runner-output"
jobs = list_runner_jobs(directory)
runner_parameters(jobs)

data = read_runner(jobs, "file_dave_lai", instruction_files="CumberlandPlain",
                   parameters={"pft:MRS:sla": [26, 39]})
plot_runner(jobs, "dave_lai", columns="total", colour_by="param:pft:MRS:sla").show()
runner_shiny(directory).run(launch_browser=True)
```

## Metadata and Custom Labelling

The built-in registry provides display names and units for most model outputs.
To add or override an entry for one plot, pass a mapping from output names to
`OutputMetadata` objects; for example `metadata={"my_output":
OutputMetadata("Soil water", units="mm")}`. Import `OutputMetadata` and
`get_output_metadata` from `lpjguess.output.metadata`. `read_dave` is available
alongside `plot_dave` from `lpjguess.output`.

### Development

Run the tests with `python -m pip install -e '.[test]'` followed by
`python -m pytest`. To refresh the bundled registry from the sibling R checkout,
run `Rscript scripts/export_metadata.R` with the R package `jsonlite` installed.
