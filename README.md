# Fitbench desktop

Needs Python 3.10 or newer.

## Run (macOS)
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python fitbench.py

## Run (Windows, PowerShell)
    py -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python fitbench.py

## Build an app
Build on each system separately (a Mac cannot build the Windows app, or the reverse).

    pip install pyinstaller            (Windows: .venv\Scripts\python -m pip install pyinstaller)
    pyinstaller --windowed --name Fitbench fitbench.py
                                       (Windows: .venv\Scripts\pyinstaller ...)

The result is in the dist folder. It is unsigned, so macOS and Windows may warn on first launch.

## Features

- CSV, TSV and text-table import with comma, semicolon, tab and pipe delimiter detection
- Decimal comma support and automatic date/clock-to-numeric conversion
- Undo/redo, block paste, row deletion, sorting and calculated or derived columns
- Linear, polynomial, power, exponential, Gaussian and sine fitting with uncertainties
- Residual plots, model comparison, theory lines, extrapolation and covariance-based derived quantities
- Analysis tab with statistics, histogram, uniformly sampled FFT, integration, interpolation and tangent
- Optional X-range selection and graph annotations
- Column operations: derivative, second derivative, running integral, smoothing and row differences
- PDF reports, CSV export and JSON session export
- Autosave to `~/.fitbench` or a folder selected in the File menu
- The table shows up to 5,000 rows at once while keeping all rows in the dataset

## Public dataset checks

The app's CSV import, fitting, analysis and PDF export were exercised with
Anscombe's quartet, Iris and monthly airline passenger datasets from the
public `mwaskom/seaborn-data` repository:
https://github.com/mwaskom/seaborn-data

These datasets are fetched for validation, not bundled with Fitbench.

The automated tests also compare weighted and unweighted linear fits and
parameter covariance against closed-form least-squares results. They verify
prediction-band uncertainty and derived-quantity propagation, including
off-diagonal covariance terms.
