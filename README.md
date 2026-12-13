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
- Collaboration beta: encrypted live sessions, peer cursors and shared comments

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

## Internet collaboration

Fitbench collaboration uses a small WebSocket relay. The relay forwards
encrypted messages but does not store datasets or comments. Each session uses
a random 256-bit AES-GCM key; that key is carried only in the invite fragment,
which the desktop client does not send to the relay. The relay does see
connection metadata (such as IP addresses, room identifiers, timing and
message sizes). Internet relays must use TLS so clients connect with `wss://`.

The relay is not hosted by this repository. To deploy one, create a single
Docker web service from `Dockerfile.relay` on a provider that supplies HTTPS
and WebSocket support. The container listens on its `PORT` environment
variable and exposes `/healthz`; keep one running instance because live rooms
are held in memory. For local testing, build and run it with
`docker build -f Dockerfile.relay -t fitbench-relay .` and
`docker run --rm -p 10000:10000 -e PORT=10000 fitbench-relay`, then use
`ws://localhost:10000`. For internet use, deploy it behind the provider's TLS
endpoint and enter its `wss://` address. In Fitbench, choose
**Collaboration → Host shared session**, then privately share the invite code.
Partners choose **Join shared session** and paste that code.

Invite codes grant full access to the shared dataset. All participants can
edit; conflicting edits are detected and require choosing which version to
keep. The host can end the session to disconnect everyone and revoke that code
for 24 hours while the relay stays running. No one can erase data already
downloaded or copied by participants. Relay restarts disconnect active
sessions and clear the temporary revocation list, so discard old codes and
start a new session afterward. Sessions support up to eight participants and
16 MB per message.
