"""Fitbench desktop: CSV tables, fitting with uncertainties, journal-style figures."""
import io, json, os, re, sys, time, uuid
import csv
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd, sympy as sp, matplotlib
from scipy.optimize import least_squares
from scipy.integrate import trapezoid
from scipy.signal import detrend as linear_detrend
from scipy.stats import chi2 as chi2_dist
from sympy.parsing.sympy_parser import parse_expr, standard_transformations, convert_xor
from PySide6 import QtCore, QtGui, QtWidgets as W
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as Canvas, NavigationToolbar2QT as Toolbar
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.mathtext import MathTextParser
from collaboration import RelayClient
from collab_protocol import MAX_MESSAGE_BYTES, create_invite, parse_invite

COLORS = ["#e64b35", "#3c5488", "#00a087", "#4dbbd5", "#f39b7f", "#7e6148"]
FUNCS = {n: getattr(sp, n) for n in "sin cos tan asin acos atan sinh cosh tanh exp log sqrt Abs".split()}
MODELS = {"(no fit)": "", "Line": "m*x + c", "Through origin": "m*x", "Quadratic": "a*x^2 + b*x + c",
          "Power": "A*x^n", "Exponential": "A*exp(k*x)", "Gaussian": "A*exp(-(x-mu)^2/(2*s^2)) + c",
          "Sine": "A*sin(w*x + p) + c"}
HELP = """1. Open a CSV from Data or File, then choose X, Y, errors and a model on Graph.
2. Use Analysis for statistics, histograms, FFT, integral, interpolation and tangents.
3. Optional X limits restrict analysis; column operations add calculated result columns.
4. Results shows fit parameters and uncertainties. Export a PDF report from File.
5. Host or join an encrypted session from Collaboration; invite codes grant file access.
Edit the table directly; paste blocks, sort by a header, and undo with Ctrl/Cmd+Z.
Hover a row or graph point to locate its partner. Drag the divider to resize."""


def ident(name):
    s = re.sub(r"\W+", "_", str(name).strip()).strip("_") or "col"
    return "c_" + s if s[0].isdigit() else s


def parse(src):
    # only arithmetic is accepted, so a formula can never run other code
    if not re.fullmatch(r"[\w\s+\-*/^().,]+", src) or "__" in src or re.search(r"\.\s*[A-Za-z_]", src):
        raise ValueError(f"not a valid formula: {src}")
    local = {n: sp.Symbol(n) for n in re.findall(r"\b[A-Za-z_]\w*", src)}
    local.update({n: f for n, f in FUNCS.items() if n in local})
    if "pi" in local:
        local["pi"] = sp.pi
    return parse_expr(src, local_dict=local, transformations=standard_transformations + (convert_xor,))


def evaluate(expr, names, values, n):
    out = sp.lambdify([sp.Symbol(k) for k in names], expr, "numpy")(*values)
    return np.broadcast_to(np.asarray(out, float), (n,)).copy()


def guess(src, x, y):
    if src == MODELS["Gaussian"]:
        return {"A": np.ptp(y), "c": y.min(), "mu": x[y.argmax()], "s": np.ptp(x) / 8}
    if src == MODELS["Sine"]:
        ws = np.linspace(np.pi / np.ptp(x), np.pi * min(len(x), 400) / np.ptp(x), 1500)
        fits = []
        for w in ws:
            M = np.c_[np.sin(w * x), np.cos(w * x), np.ones_like(x)]
            co = np.linalg.lstsq(M, y, rcond=None)[0]
            fits.append((np.sum((M @ co - y) ** 2), w, co))
        _, w, (a, b, c) = min(fits, key=lambda f: f[0])
        return {"A": np.hypot(a, b), "w": w, "p": np.arctan2(b, a), "c": c}
    return {}


def fit(src, x, y, xe, ye, start=""):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
        raise ValueError("X and Y must be one-dimensional arrays of equal length")
    for label, errors in (("X", xe), ("Y", ye)):
        if errors is not None:
            errors = np.asarray(errors, dtype=float)
            if errors.ndim != 1 or errors.shape != x.shape:
                raise ValueError(f"{label} errors must match the data")
            if np.any(errors < 0):
                raise ValueError(f"{label} errors must not be negative")
            if label == "X":
                xe = errors
            else:
                ye = errors
    expr = parse(src)
    X = sp.Symbol("x")
    names = sorted(str(s) for s in expr.free_symbols if s != X)
    if not names or len(x) <= len(names):
        raise ValueError("the model needs parameters, and more points than parameters")
    f = lambda xv, p: evaluate(expr, ["x", *names], [xv, *p], len(xv))
    given = dict(t.replace(" ", "").split("=") for t in start.split(",") if "=" in t)
    auto = guess(src, x, y)
    p = np.array([float(given.get(k, auto.get(k, 1))) for k in names])
    sig = np.ones_like(x)
    for _ in range(5 if xe is not None else 1):
        if xe is not None or ye is not None:
            slope = evaluate(sp.diff(expr, X), ["x", *names], [x, *p], len(x))
            sig = np.hypot(0 if ye is None else ye, 0 if xe is None else slope * xe) * np.ones_like(x)
            if not np.all(sig > 0):
                raise ValueError("every point needs an error above zero")
        res = least_squares(lambda q: (y - f(x, q)) / sig, p, method="lm")
        p = res.x
    chi, dof = float(np.sum(res.fun ** 2)), len(x) - len(p)
    cov = np.linalg.pinv(res.jac.T @ res.jac)
    weighted = xe is not None or ye is not None
    if not weighted:
        cov *= chi / dof
    return dict(expr=expr, names=names, p=p, cov=cov, chi=chi, dof=dof, weighted=weighted, f=f,
                aic=(chi if weighted else len(x) * np.log(chi / len(x) + 1e-300)) + 2 * len(p))


def quantity_with_uncertainty(src, names, params, covariance):
    expr = parse(src)
    parameter_values = dict(zip(names, params))
    used = sorted(map(str, expr.free_symbols))
    unknown = [name for name in used if name not in parameter_values]
    if unknown:
        raise ValueError("unknown fitted parameter(s): " + ", ".join(unknown))
    covariance = np.asarray(covariance, dtype=float)
    if covariance.shape != (len(names), len(names)):
        raise ValueError("parameter covariance has an invalid shape")
    substitutions = {sp.Symbol(name): parameter_values[name] for name in used}
    value = float(expr.subs(substitutions).evalf())
    gradient = np.array([
        float(sp.diff(expr, sp.Symbol(name)).subs(substitutions).evalf())
        for name in used
    ])
    indices = [names.index(name) for name in used]
    cov = covariance[np.ix_(indices, indices)]
    variance = float(gradient @ cov @ gradient)
    tolerance = 1e-12 * max(1.0, np.linalg.norm(cov) * np.dot(gradient, gradient))
    if variance < -tolerance:
        raise ValueError("derived quantity has negative variance")
    if not np.isfinite(value) or not np.isfinite(variance):
        raise ValueError("derived quantity is not finite")
    return value, float(np.sqrt(max(variance, 0.0))), expr


def band(r, xs):
    grads = []
    for j, v in enumerate(r["p"]):
        h = 1e-6 * (abs(v) or 1)
        q = r["p"].copy(); q[j] += h
        grads.append((r["f"](xs, q) - r["f"](xs, r["p"])) / h)
    G = np.array(grads)
    variance = np.einsum("ik,ij,jk->k", G, r["cov"], G)
    return np.sqrt(np.maximum(variance, 0.0))


def pm(v, e):
    if not (np.isfinite(e) and e > 0):
        return f"{v:.6g} (no error estimate)"
    d = -int(np.floor(np.log10(e)))
    d = -int(np.floor(np.log10(round(e, d))))
    return f"{round(v, d):.{max(d, 0)}f} ± {round(e, d):.{max(d, 0)}f}"


def parse_csv_text(text):
    lines = [line for line in text.lstrip("\ufeff").splitlines() if line.strip()]
    if not lines:
        raise ValueError("the CSV file is empty")
    first = lines[0]
    sample = "\n".join(lines[:20])
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        sep = dialect.delimiter
    except csv.Error:
        sep = max((",", ";", "\t", "|"), key=lambda c: first.count(c))
    decimal = "," if sep == ";" or (sep == "," and first.count(";") == 0 and
                                    re.search(r"^\s*[^,\n]+,[^,\n]*,\d+\s*", sample)) else "."
    frame = pd.read_csv(io.StringIO("\n".join(lines)), sep=sep, decimal=decimal)
    frame = frame.dropna(axis=1, how="all")
    for c in frame.columns:
        if pd.api.types.is_numeric_dtype(frame[c]):
            continue
        values = frame[c].astype("string").str.strip()
        if sep in (";", "\t", "|"):
            values = values.str.replace(",", ".", regex=False)
        converted = pd.to_numeric(values, errors="coerce")
        nonempty = values.notna() & values.ne("")
        if nonempty.any() and converted[nonempty].notna().all():
            frame[c] = converted
    frame.columns = [ident(c) for c in frame.columns]
    unique = []
    used = set()
    for c in frame.columns:
        name, k = c, 2
        while name in used:
            name, k = f"{c}_{k}", k + 1
        used.add(name); unique.append(name)
    frame.columns = unique
    return frame


def convert_dates(frame):
    converted = {}
    for c in frame.columns:
        if not (pd.api.types.is_object_dtype(frame[c]) or pd.api.types.is_string_dtype(frame[c])):
            continue
        values = frame[c].dropna().astype(str).str.strip()
        if not len(values):
            continue
        clock = values.str.match(r"^\d{1,2}:\d{2}(:\d{2}(?:\.\d+)?)?$")
        date_like = values.str.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[ T].*)?$|^[A-Za-z]{3} \d{1,2},? \d{4}")
        if len(values) and clock.mean() > .8:
            seconds = values.map(lambda s: sum(float(p) * 60 ** (2-i) for i, p in enumerate(s.split(":"))))
            frame[c] = seconds
            converted[c] = c + (" (seconds)" if values.iloc[0].count(":") == 2 else " (minutes)")
        elif len(values) and date_like.mean() > .8:
            parsed = pd.to_datetime(values, errors="coerce")
            if parsed.notna().mean() > .8:
                origin = parsed.dropna().min()
                frame[c] = (parsed - origin).dt.total_seconds() / 86400
                converted[c] = c + " (days since " + origin.strftime("%Y-%m-%d") + ")"
    return converted


def analyze(action, x, y, value=None, detrend=False):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if not len(y):
        raise ValueError("The selected range has no valid data points.")
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    result = {"text": "", "plot": None}

    if action == "Statistics":
        sd = float(np.std(y, ddof=1)) if len(y) > 1 else 0.0
        result["text"] = (
            f"Points: {len(y)}\nMean: {np.mean(y):.8g}\nMedian: {np.median(y):.8g}\n"
            f"Minimum: {np.min(y):.8g}\nMaximum: {np.max(y):.8g}\n"
            f"Standard deviation: {sd:.8g}\nStandard error: {sd / np.sqrt(len(y)):.8g}"
        )
    elif action == "Histogram":
        counts, edges = np.histogram(y, bins="auto")
        centers = (edges[:-1] + edges[1:]) / 2
        result["text"] = f"Histogram of {len(y)} points\nBin width: {edges[1]-edges[0]:.8g}"
        result["plot"] = ("histogram", centers, counts, edges)
    elif action == "FFT":
        if len(x) < 2:
            raise ValueError("FFT needs at least two points.")
        dx = np.diff(x)
        spacing = float(np.median(dx))
        if spacing <= 0 or not np.allclose(dx, spacing, rtol=1e-3, atol=max(abs(spacing) * 1e-9, 1e-12)):
            raise ValueError("FFT requires evenly spaced X values. Resample the data first.")
        signal = linear_detrend(y, type="linear") if detrend else y - np.mean(y)
        amplitudes = np.abs(np.fft.rfft(signal)) / len(y)
        if len(y) > 1:
            amplitudes[1:-1 if len(y) % 2 == 0 else None] *= 2
        frequencies = np.fft.rfftfreq(len(y), d=spacing)
        trend_text = "Linear trend removed" if detrend else "Mean removed"
        result["text"] = f"FFT of {len(y)} evenly spaced points\nSample spacing: {spacing:.8g}\n{trend_text}"
        result["plot"] = ("fft", frequencies, amplitudes, None)
    elif action == "Integral":
        result["text"] = f"Trapezoidal integral: {trapezoid(y, x):.10g}"
    elif action == "Interpolate":
        if value is None or value < x.min() or value > x.max():
            raise ValueError("Enter an X value inside the selected data range.")
        unique, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
        if np.any(counts > 1):
            means = np.bincount(inverse, weights=y) / counts
            interpolated = np.interp(value, unique, means)
            note = "\nRepeated X values averaged before interpolation."
        else:
            interpolated = np.interp(value, unique, y)
            note = ""
        result["text"] = f"Interpolated Y at X = {value:.8g}: {interpolated:.10g}{note}"
    elif action == "Tangent":
        if value is None or value < x.min() or value > x.max():
            raise ValueError("Enter an X value inside the selected data range.")
        unique, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
        if len(unique) < 2:
            raise ValueError("Tangent requires at least two distinct X values.")
        means = np.bincount(inverse, weights=y) / counts
        count = min(5, len(unique))
        nearest = np.argsort(np.abs(unique - value), kind="stable")[:count]
        slope, intercept = np.polyfit(unique[nearest], means[nearest], 1)
        y_value = float(slope * value + intercept)
        duplicate_note = "\nRepeated X values averaged before fitting." if np.any(counts > 1) else ""
        result["text"] = f"Local linear tangent at X = {value:.8g}\nSlope: {slope:.10g}\nY: {y_value:.10g}{duplicate_note}"
        result["plot"] = ("tangent", np.array([x.min(), x.max()]),
                          slope * (np.array([x.min(), x.max()]) - value) + y_value, (value, y_value))
    else:
        raise ValueError(f"Unknown analysis: {action}")
    return result


def column_operation_values(operation, x, y, window=3):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    indices = np.flatnonzero(valid)
    if len(indices) < 2:
        raise ValueError("At least two valid points are required.")
    order = np.argsort(x[valid], kind="stable")
    indices = indices[order]
    xs, ys = x[indices], y[indices]
    if operation in ("derivative", "second_derivative", "integral") and np.any(np.diff(xs) <= 0):
        raise ValueError("X values must be distinct for this operation.")
    if operation == "derivative":
        values = np.gradient(ys, xs)
        name = "derivative"
    elif operation == "second_derivative":
        values = np.gradient(np.gradient(ys, xs), xs)
        name = "second_derivative"
    elif operation == "integral":
        values = np.concatenate([[0.0], np.cumsum((ys[:-1] + ys[1:]) * np.diff(xs) / 2)])
        name = "integral"
    elif operation == "smooth":
        if window < 2 or window > len(ys):
            raise ValueError("Smoothing window must be between 2 and the number of valid points.")
        values = np.convolve(ys, np.ones(window) / window, mode="same")
        name = f"smooth_{window}"
    elif operation == "difference":
        values = np.concatenate([[np.nan], np.diff(ys)])
        name = "difference"
    else:
        raise ValueError(f"Unknown column operation: {operation}")
    output = np.full(len(y), np.nan)
    output[indices] = values
    return name, output


class Job(QtCore.QThread):
    """Runs fits away from the interface so large files do not freeze it."""
    def __init__(self, work):
        super().__init__(); self.work, self.out = work, []

    def run(self):
        for item in self.work:
            try:
                item["fit"] = fit(item["model"], *item["data"], item["guess"]) if item["model"] else None
            except Exception as e:
                item["fit"], item["error"] = None, str(e)
            self.out.append(item)


class Model(QtCore.QAbstractTableModel):
    def __init__(self, app):
        super().__init__(); self.app = app

    def rowCount(self, parent=None): return min(len(self.app.df), getattr(self.app, "table_limit", 5000))
    def columnCount(self, parent=None): return len(self.app.df.columns)

    def data(self, i, role=QtCore.Qt.DisplayRole):
        if role in (QtCore.Qt.DisplayRole, QtCore.Qt.EditRole):
            v = self.app.df.iat[i.row(), i.column()]
            return "" if pd.isna(v) else f"{v:.10g}" if isinstance(v, (float, np.floating)) else str(v)
        if role == QtCore.Qt.ItemDataRole.BackgroundRole:
            for n, peer in enumerate(self.app.remote_peers.values()):
                if peer.get("selection") == [i.row(), i.column()]:
                    return QtGui.QColor(COLORS[n % len(COLORS)]).lighter(175)

    def headerData(self, k, side, role=QtCore.Qt.DisplayRole):
        if role == QtCore.Qt.DisplayRole:
            if side == QtCore.Qt.Vertical:
                return str(k + 1)
            c = self.app.df.columns[k]
            return c + (f"\n± {self.app.err[c]}" if c in self.app.err else "\nƒ" if c in self.app.calc else "")

    def flags(self, i):
        base = QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable
        return base if self.app.df.columns[i.column()] in self.app.calc else base | QtCore.Qt.ItemIsEditable

    def setData(self, i, text, role=QtCore.Qt.EditRole):
        self.app.change(lambda: self.app.put(i.row(), i.column(), text))
        return True


class App(W.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Fitbench"); self.resize(1300, 800)
        app = W.QApplication.instance()
        app.setStyle("Fusion")
        palette = QtGui.QPalette()
        palette.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor("#f4f6f8"))
        palette.setColor(QtGui.QPalette.ColorRole.WindowText, QtGui.QColor("#23384d"))
        palette.setColor(QtGui.QPalette.ColorRole.Base, QtGui.QColor("#ffffff"))
        palette.setColor(QtGui.QPalette.ColorRole.AlternateBase, QtGui.QColor("#f0f3f6"))
        palette.setColor(QtGui.QPalette.ColorRole.Text, QtGui.QColor("#23384d"))
        palette.setColor(QtGui.QPalette.ColorRole.Button, QtGui.QColor("#e9eef3"))
        palette.setColor(QtGui.QPalette.ColorRole.ButtonText, QtGui.QColor("#23384d"))
        palette.setColor(QtGui.QPalette.ColorRole.Highlight, QtGui.QColor("#1f5f99"))
        palette.setColor(QtGui.QPalette.ColorRole.HighlightedText, QtGui.QColor("#ffffff"))
        app.setPalette(palette)
        self.setStyleSheet("""
            QTabBar::tab { background: #e9eef3; color: #23384d; padding: 8px 14px; }
            QTabBar::tab:selected { background: #1f5f99; color: white; }
            QTabWidget::pane { border: 1px solid #c8d0d8; }
            QGroupBox { margin-top: 10px; padding-top: 8px; border: 1px solid #c8d0d8; }
            QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #23384d; }
            QPushButton { padding: 6px 10px; }
            QLineEdit, QComboBox, QSpinBox, QPlainTextEdit { background: white; min-height: 26px; padding: 2px 6px; }
        """)
        self.annotations, self.tangents = [], []
        self.collab_client = None
        self.collab_is_host = False
        self.collab_id = uuid.uuid4().hex
        self.collab_name = ""
        self.collab_invite_code = ""
        self.collab_revision = 0
        self.collab_ready = False
        self.collab_pending = None
        self.collab_dirty = False
        self._applying_shared_state = False
        self.collab_comments = []
        self.remote_peers = {}
        L = np.arange(1, 7) * 0.2
        self.df = pd.DataFrame({"L": L, "L_err": 0.02, "T": [.91, 1.26, 1.56, 1.78, 2.02, 2.19], "T_err": 0.02})
        self.df["T_sq"] = self.df["T"] ** 2
        self.err, self.calc = {"L": "L_err", "T": "T_err"}, {"T_sq": "T^2"}
        self.series = [dict(x="L", y="T_sq", xe="L_err", ye="T_sq_err", model=MODELS["Line"], guess="")]
        self.undo_stack, self.redo_stack, self.results, self.job, self.again = [], [], [], None, False

        self.recalculate()
        self.model = Model(self)
        self.table = W.QTableView(); self.table.setModel(self.model); self.table.setMouseTracking(True)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setDefaultSectionSize(90)
        self.table.entered.connect(lambda i: self.mark(i.row()))
        self.table.selectionModel().currentRowChanged.connect(lambda i, _: self.mark(i.row()))
        self.table.horizontalHeader().sectionClicked.connect(self.sort)
        QtGui.QShortcut(QtGui.QKeySequence.Paste, self.table, self.paste)

        self.fig = Figure(layout="constrained"); self.canvas = Canvas(self.fig)
        self.canvas.mpl_connect("motion_notify_event", self.hover)
        self.which = W.QComboBox(); self.which.currentIndexChanged.connect(self.show_series)
        self.boxes = {k: W.QComboBox() for k in ("x", "y", "xe", "ye")}
        self.pick = W.QComboBox(); self.pick.addItems(MODELS)
        self.formula, self.start, self.title, self.xlab, self.ylab = (W.QLineEdit() for _ in range(5))
        self.pick.textActivated.connect(lambda t: self.formula.setText(MODELS[t]))
        self.theory = W.QPlainTextEdit()
        self.theory.setPlaceholderText("name : formula in x")
        self.theory.setMaximumHeight(64)
        self.quantities = W.QPlainTextEdit()
        self.quantities.setPlaceholderText("g = 4*pi^2/m; k = a/b")
        self.quantities.setMaximumHeight(64)
        self.extrapolate = W.QLineEdit()
        self.extrapolate.setPlaceholderText("x value")
        self.residuals = W.QCheckBox("Residual plot"); self.residuals.setChecked(True)
        fit_group = W.QGroupBox("Fit setup")
        form = W.QGridLayout(fit_group)
        fields = [("Series", self.which), ("X", self.boxes["x"]), ("Y", self.boxes["y"]), ("X error", self.boxes["xe"]),
                  ("Y error", self.boxes["ye"]), ("Model", self.pick), ("Formula", self.formula), ("Guesses", self.start)]
        for n, (label, widget) in enumerate(fields):
            form.addWidget(W.QLabel(label), n // 2, 2 * (n % 2)); form.addWidget(widget, n // 2, 2 * (n % 2) + 1)
        advanced_toggle = W.QToolButton()
        advanced_toggle.setText("Figure and additional model options")
        advanced_toggle.setCheckable(True)
        advanced_toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        advanced_toggle.setArrowType(QtCore.Qt.RightArrow)
        advanced = W.QGroupBox("Additional options")
        advanced_form = W.QGridLayout(advanced)
        advanced_fields = [("Title", self.title), ("X label", self.xlab), ("Y label", self.ylab),
                           ("Extrapolate X", self.extrapolate)]
        for n, (label, widget) in enumerate(advanced_fields):
            advanced_form.addWidget(W.QLabel(label), n // 2, 2 * (n % 2))
            advanced_form.addWidget(widget, n // 2, 2 * (n % 2) + 1)
        advanced_form.addWidget(W.QLabel("Theory lines"), 2, 0)
        advanced_form.addWidget(self.theory, 2, 1)
        advanced_form.addWidget(W.QLabel("Derived quantities"), 2, 2)
        advanced_form.addWidget(self.quantities, 2, 3)
        advanced.setVisible(False)

        def toggle_advanced(visible):
            advanced.setVisible(visible)
            advanced_toggle.setArrowType(QtCore.Qt.DownArrow if visible else QtCore.Qt.RightArrow)

        advanced_toggle.toggled.connect(toggle_advanced)
        buttons = W.QHBoxLayout()
        for text, fn in [("Plot and fit", self.apply), ("Add series", self.add_series),
                         ("Remove series", self.remove_series), ("Compare models", self.compare)]:
            b = W.QPushButton(text); b.clicked.connect(fn); buttons.addWidget(b)
        buttons.addWidget(self.residuals); self.residuals.toggled.connect(lambda _: self.draw())
        graph = W.QWidget(); lay = W.QVBoxLayout(graph)
        lay.addWidget(fit_group); lay.addWidget(advanced_toggle); lay.addWidget(advanced); lay.addLayout(buttons)
        lay.addWidget(Toolbar(self.canvas, self)); lay.addWidget(self.canvas, 1)

        self.log = W.QPlainTextEdit(readOnly=True)
        self.eq = Figure(); results = W.QSplitter(QtCore.Qt.Vertical)
        results.addWidget(Canvas(self.eq)); results.addWidget(self.log)
        helpbox = W.QPlainTextEdit(HELP, readOnly=True)
        data = W.QWidget()
        data_layout = W.QVBoxLayout(data)
        data_layout.addWidget(W.QLabel("Load and edit the dataset shown in the table on the left."))
        self.data_summary = W.QLabel()
        data_layout.addWidget(self.data_summary)
        file_group = W.QGroupBox("Import and export")
        file_layout = W.QGridLayout(file_group)
        self.open_csv_button = W.QPushButton("Open CSV…")
        self.save_csv_button = W.QPushButton("Save data as CSV…")
        self.open_session_button = W.QPushButton("Open session…")
        self.save_session_button = W.QPushButton("Save session…")
        for button, fn in ((self.open_csv_button, self.open_csv), (self.save_csv_button, self.save_csv),
                           (self.open_session_button, self.open_session), (self.save_session_button, self.save_session)):
            button.clicked.connect(lambda _=False, fn=fn: self.safe(fn))
        for n, button in enumerate((self.open_csv_button, self.save_csv_button,
                                    self.open_session_button, self.save_session_button)):
            file_layout.addWidget(button, n // 2, n % 2)
        data_layout.addWidget(file_group)
        edit_group = W.QGroupBox("Edit data")
        edit_layout = W.QGridLayout(edit_group)
        edit_actions = [
            ("Calculated column…", self.add_calc), ("Set error column…", self.set_error),
            ("Rename column…", self.rename), ("Delete column", self.delete_column),
            ("Add row", lambda: self.change(self.add_row)), ("Delete selected rows", self.delete_rows),
            ("Undo", self.undo), ("Redo", self.redo),
        ]
        for n, (label, fn) in enumerate(edit_actions):
            button = W.QPushButton(label)
            button.clicked.connect(lambda _=False, fn=fn: self.safe(fn))
            edit_layout.addWidget(button, n // 2, n % 2)
        data_layout.addWidget(edit_group)
        data_layout.addWidget(W.QLabel("Select a cell in the table before deleting rows or changing a column."))
        data_layout.addStretch(1)
        collaboration = W.QWidget()
        collaboration_layout = W.QVBoxLayout(collaboration)
        collaboration_layout.addWidget(W.QLabel(
            "Share this dataset with invited collaborators. File contents and comments are end-to-end encrypted."
        ))
        self.collab_status = W.QLabel("Not sharing")
        self.collab_peers_label = W.QLabel("No collaborators connected.")
        self.collab_peers_label.setWordWrap(True)
        collaboration_layout.addWidget(self.collab_status)
        collaboration_layout.addWidget(self.collab_peers_label)
        collaboration_buttons = W.QHBoxLayout()
        for label, fn in (
            ("Host session…", self.start_collaboration),
            ("Join session…", self.join_collaboration),
            ("Copy invite", self.copy_collaboration_invite),
            ("End session", self.end_collaboration),
        ):
            button = W.QPushButton(label)
            button.clicked.connect(lambda _=False, fn=fn: self.safe(fn))
            collaboration_buttons.addWidget(button)
        collaboration_layout.addLayout(collaboration_buttons)
        collaboration_layout.addWidget(W.QLabel(
            "Invite codes grant full access to the shared file. Share them privately; ending a session disconnects everyone."
        ))
        self.collab_comment_list = W.QListWidget()
        self.collab_comment_list.setWordWrap(True)
        collaboration_layout.addWidget(self.collab_comment_list, 1)
        self.collab_comment_input = W.QPlainTextEdit()
        self.collab_comment_input.setPlaceholderText("Write a comment for everyone in this session")
        self.collab_comment_input.setMaximumHeight(90)
        collaboration_layout.addWidget(self.collab_comment_input)
        send_comment = W.QPushButton("Send comment")
        send_comment.clicked.connect(self.add_collaboration_comment)
        collaboration_layout.addWidget(send_comment)

        analysis = W.QWidget()
        analysis_layout = W.QVBoxLayout(analysis)
        self.analysis_series_label = W.QLabel("Choose a series on the Graph tab.")
        analysis_layout.addWidget(self.analysis_series_label)
        analysis_layout.addWidget(W.QLabel("Optional X limits restrict analysis to points within the range."))
        analysis_form = W.QGridLayout()
        self.analysis_action = W.QComboBox()
        self.analysis_action.addItems(["Statistics", "Histogram", "FFT", "Integral", "Interpolate", "Tangent"])
        self.analysis_value = W.QLineEdit()
        self.analysis_value.setPlaceholderText("For interpolation or tangent")
        self.analysis_from = W.QLineEdit()
        self.analysis_from.setPlaceholderText("Start X")
        self.analysis_to = W.QLineEdit()
        self.analysis_to.setPlaceholderText("End X")
        self.fft_detrend = W.QCheckBox("Remove linear trend for FFT")
        self.fft_detrend.setChecked(True)
        self.fft_detrend.setVisible(False)
        self.analysis_action.currentTextChanged.connect(
            lambda text: self.fft_detrend.setVisible(text == "FFT")
        )
        self.analysis_run = W.QPushButton("Run analysis")
        self.analysis_run.clicked.connect(self.run_selected_analysis)
        analysis_form.addWidget(W.QLabel("Analysis"), 0, 0)
        analysis_form.addWidget(self.analysis_action, 0, 1, 1, 2)
        analysis_form.addWidget(self.analysis_run, 0, 3)
        analysis_form.addWidget(W.QLabel("X value"), 1, 0)
        analysis_form.addWidget(self.analysis_value, 1, 1)
        analysis_form.addWidget(W.QLabel("Optional X range"), 1, 2)
        analysis_form.addWidget(self.analysis_from, 1, 3)
        analysis_form.addWidget(self.analysis_to, 1, 4)
        analysis_form.addWidget(self.fft_detrend, 2, 0, 1, 3)
        analysis_layout.addLayout(analysis_form)
        operation_group = W.QGroupBox("Create a column operation")
        operation_form = W.QGridLayout(operation_group)
        self.operation_action = W.QComboBox()
        self.operation_action.addItems(["Derivative", "Second derivative", "Running integral", "Smoothed", "Row differences"])
        self.operation_y = W.QComboBox()
        self.operation_x = W.QComboBox()
        self.operation_window = W.QSpinBox()
        self.operation_window.setRange(2, 10000)
        self.operation_window.setValue(3)
        operation_button = W.QPushButton("Create column")
        operation_button.clicked.connect(self.run_selected_column_operation)
        operation_form.addWidget(W.QLabel("Operation"), 0, 0)
        operation_form.addWidget(self.operation_action, 0, 1, 1, 3)
        operation_form.addWidget(W.QLabel("Y column"), 1, 0)
        operation_form.addWidget(self.operation_y, 1, 1)
        operation_form.addWidget(W.QLabel("X column"), 1, 2)
        operation_form.addWidget(self.operation_x, 1, 3)
        operation_form.addWidget(W.QLabel("Smooth window"), 2, 0)
        operation_form.addWidget(self.operation_window, 2, 1)
        operation_form.addWidget(operation_button, 2, 2, 1, 2)
        analysis_layout.addWidget(operation_group)
        annotation_row = W.QHBoxLayout()
        self.annotation_text = W.QLineEdit()
        self.annotation_text.setPlaceholderText("Graph annotation")
        self.annotation_x = W.QLineEdit()
        self.annotation_x.setPlaceholderText("Annotation X")
        add_annotation = W.QPushButton("Add annotation")
        add_annotation.clicked.connect(self.add_graph_annotation)
        clear_annotations = W.QPushButton("Clear annotations")
        clear_annotations.clicked.connect(self.clear_graph_annotations)
        clear_tangents = W.QPushButton("Clear tangent")
        clear_tangents.clicked.connect(self.clear_graph_tangents)
        for widget in (self.annotation_text, self.annotation_x, add_annotation, clear_annotations, clear_tangents):
            annotation_row.addWidget(widget)
        analysis_layout.addLayout(annotation_row)
        self.analysis_output = W.QPlainTextEdit(readOnly=True)
        self.analysis_output.setPlaceholderText("Analysis results will appear here.")
        self.analysis_output.setMaximumBlockCount(1000)
        analysis_layout.addWidget(self.analysis_output, 1)
        self.analysis_figure = Figure()
        self.analysis_canvas = Canvas(self.analysis_figure)
        analysis_layout.addWidget(self.analysis_canvas, 2)
        self.analysis_canvas.hide()
        self.tabs = W.QTabWidget()
        for widget, name in [(data, "Data"), (graph, "Graph"), (analysis, "Analysis"),
                             (results, "Results"), (collaboration, "Collaboration"), (helpbox, "Help")]:
            self.tabs.addTab(widget, name)
        split = W.QSplitter(); split.addWidget(self.table); split.addWidget(self.tabs)
        split.setSizes([560, 740]); self.setCentralWidget(split)
        self.autosave_status = W.QLabel("Autosave: ready")
        self.statusBar().addPermanentWidget(self.autosave_status)
        self.table_limit = 5000
        self.menus(); self.refresh()
        self.autosave_timer = QtCore.QTimer(self)
        self.autosave_timer.setInterval(2000)
        self.autosave_timer.setSingleShot(True)
        self.autosave_timer.timeout.connect(self.autosave)
        self.collab_send_timer = QtCore.QTimer(self)
        self.collab_send_timer.setInterval(400)
        self.collab_send_timer.setSingleShot(True)
        self.collab_send_timer.timeout.connect(self.flush_collaboration_state)
        self.collab_presence_timer = QtCore.QTimer(self)
        self.collab_presence_timer.setInterval(5000)
        self.collab_presence_timer.timeout.connect(self.send_collaboration_presence)
        self.collab_presence_timer.start()
        self.table.selectionModel().currentChanged.connect(self.send_collaboration_presence)
        self.tabs.currentChanged.connect(self.send_collaboration_presence)
        self.which.currentIndexChanged.connect(self.send_collaboration_presence)
        self.populate_operation_columns()
        for widget in (self.title, self.xlab, self.ylab, self.extrapolate,
                       self.theory, self.quantities):
            signal = widget.textChanged if hasattr(widget, "textChanged") else None
            if signal is not None:
                signal.connect(self.text_fields_changed)
        self.restore_autosave()

    def menus(self):
        spec = {"File": [("Open CSV…", self.open_csv, "Ctrl+O"), ("Save data as CSV…", self.save_csv, ""),
                         ("Open session…", self.open_session, ""), ("Save session…", self.save_session, "Ctrl+S"),
                         ("Export report (PDF)…", self.report, "Ctrl+E"),
                         ("Choose autosave folder…", self.choose_autosave_folder, "")],
                "Edit": [("Undo", self.undo, QtGui.QKeySequence.Undo), ("Redo", self.redo, QtGui.QKeySequence.Redo)],
                "Data": [("Calculated column…", self.add_calc, ""), ("Set error column…", self.set_error, ""),
                         ("Rename column…", self.rename, ""), ("Delete column", self.delete_column, ""),
                         ("Add row", lambda: self.change(self.add_row), ""),
                         ("Delete selected rows", self.delete_rows, "")],
                "Collaboration": [("Host shared session…", self.start_collaboration, ""),
                                 ("Join shared session…", self.join_collaboration, ""),
                                 ("Copy invite code", self.copy_collaboration_invite, ""),
                                 ("End shared session", self.end_collaboration, "")]}
        for title, actions in spec.items():
            menu = self.menuBar().addMenu(title)
            for text, fn, key in actions:
                a = menu.addAction(text); a.triggered.connect(lambda _=False, fn=fn: self.safe(fn))
                if key:
                    a.setShortcut(QtGui.QKeySequence(key))

    def safe(self, fn):
        try:
            fn()
        except Exception as e:
            W.QMessageBox.warning(self, "Fitbench", str(e))

    def text_fields_changed(self, *_):
        self.autosave_timer.start()
        self.schedule_collaboration_state()

    def start_collaboration(self):
        if self.collab_client:
            raise ValueError("End the current collaboration before starting another.")
        relay_url, ok = W.QInputDialog.getText(
            self, "Host a shared session", "Relay URL (wss://; local testing may use ws://localhost)",
            text=os.environ.get("FITBENCH_RELAY_URL", ""),
        )
        if not ok:
            return
        name, ok = W.QInputDialog.getText(self, "Host a shared session", "Your display name:")
        if not ok:
            return
        invite, invite_code = create_invite(relay_url)
        self._start_collaboration(invite, name, True, invite_code)
        self._show_collaboration_invite(invite_code)

    def join_collaboration(self):
        if self.collab_client:
            raise ValueError("End the current collaboration before joining another.")
        invite_code, ok = W.QInputDialog.getText(
            self, "Join a shared session", "Paste the private invite code:"
        )
        if not ok:
            return
        invite = parse_invite(invite_code)
        name, ok = W.QInputDialog.getText(self, "Join a shared session", "Your display name:")
        if not ok:
            return
        self._start_collaboration(invite, name, False, invite_code.strip())

    def _start_collaboration(self, invite, name, is_host, invite_code):
        name = " ".join(name.strip().split())[:32]
        if not name:
            raise ValueError("Enter a display name.")
        self.collab_is_host = is_host
        self.collab_name = name
        self.collab_invite_code = invite_code
        self.collab_revision = 0 if is_host else -1
        self.collab_ready = is_host
        self.collab_pending = None
        self.collab_dirty = False
        self.remote_peers.clear()
        self.collab_client = RelayClient(invite, self.collab_id, name)
        self.collab_client.message_received.connect(self.handle_collaboration_message)
        self.collab_client.status_changed.connect(self.collab_status.setText)
        self.collab_client.error_occurred.connect(
            lambda message: self.statusBar().showMessage(message, 7000)
        )
        self.collab_status.setText("Connecting securely…")
        self._refresh_collaboration_peers()
        self.collab_client.start()

    def _show_collaboration_invite(self, invite_code):
        dialog = W.QDialog(self)
        dialog.setWindowTitle("Invite a collaborator")
        layout = W.QVBoxLayout(dialog)
        layout.addWidget(W.QLabel(
            "This code contains the session key. Anyone who receives it can access the shared file. Share it privately."
        ))
        code = W.QLineEdit(invite_code)
        code.setReadOnly(True)
        code.selectAll()
        layout.addWidget(code)
        buttons = W.QHBoxLayout()
        copy = W.QPushButton("Copy invite")
        copy.clicked.connect(lambda: W.QApplication.clipboard().setText(invite_code))
        done = W.QPushButton("Done")
        done.clicked.connect(dialog.accept)
        buttons.addWidget(copy)
        buttons.addStretch(1)
        buttons.addWidget(done)
        layout.addLayout(buttons)
        dialog.resize(640, 150)
        dialog.exec()

    def copy_collaboration_invite(self):
        if not self.collab_invite_code:
            raise ValueError("Host a shared session first to create an invite code.")
        W.QApplication.clipboard().setText(self.collab_invite_code)
        self.statusBar().showMessage("Invite code copied. Share it privately.", 5000)

    def schedule_collaboration_state(self):
        if self.collab_client and not self._applying_shared_state:
            self.collab_dirty = True
            self.collab_send_timer.start()

    def flush_collaboration_state(self):
        if (
            not self.collab_client or not self.collab_dirty
            or self._applying_shared_state or not self.collab_ready
        ):
            return
        if self.collab_pending is not None:
            return
        data = self.session_data()
        encoded = json.dumps(data, sort_keys=True, separators=(",", ":"))
        if self.collab_is_host:
            self.collab_revision += 1
            if not self._send_collaboration_event({
                "type": "state", "revision": self.collab_revision,
                "origin": self.collab_id, "data": data,
            }):
                self.collab_revision -= 1
            self.collab_dirty = False
        else:
            sent = self._send_collaboration_event({
                "type": "proposal", "base_revision": self.collab_revision,
                "origin": self.collab_id, "data": data,
            })
            if sent:
                self.collab_pending = {"encoded": encoded}
                self.collab_dirty = False
            else:
                self.collab_dirty = False

    def _send_collaboration_event(self, message):
        if not self.collab_client:
            return False
        try:
            self.collab_client.send(message)
            return True
        except ValueError as error:
            self.collab_status.setText(str(error))
            return False

    def send_collaboration_presence(self, *_):
        if not self.collab_client:
            return
        index = self.table.currentIndex()
        selection = [index.row(), index.column()] if index.isValid() else None
        self._send_collaboration_event({
            "type": "presence", "id": self.collab_id, "name": self.collab_name,
            "selection": selection, "tab": self.tabs.tabText(self.tabs.currentIndex()),
            "series": self.which.currentIndex(),
        })
        now = time.monotonic()
        expired = [
            peer_id for peer_id, peer in self.remote_peers.items()
            if now - peer.get("last_seen", now) > 18
        ]
        for peer_id in expired:
            self.remote_peers.pop(peer_id, None)
        if expired:
            self._refresh_collaboration_peers()
            self.model.layoutChanged.emit()

    def _refresh_collaboration_peers(self):
        if not hasattr(self, "collab_peers_label"):
            return
        peers = []
        for peer in self.remote_peers.values():
            detail = peer["name"]
            if peer.get("tab"):
                detail += f" — {peer['tab']}"
            series_index = peer.get("series", -1)
            if isinstance(series_index, int) and 0 <= series_index < len(self.series):
                series = self.series[series_index]
                detail += f" · {series['y']} vs {series['x']}"
            row, col = peer.get("selection") or (-1, -1)
            if 0 <= row < len(self.df) and 0 <= col < len(self.df.columns):
                detail += f", row {row + 1} ({self.df.columns[col]})"
            peers.append(detail)
        if peers:
            self.collab_peers_label.setText(
                f"You ({self.collab_name}) and connected collaborators: {', '.join(peers)}"
            )
        elif self.collab_client:
            self.collab_peers_label.setText(f"You ({self.collab_name}); waiting for collaborators.")
        else:
            self.collab_peers_label.setText("No collaborators connected.")

    def _merge_collaboration_comments(self, comments):
        merged = {}
        for item in [*self.collab_comments, *(comments if isinstance(comments, list) else [])]:
            if not isinstance(item, dict):
                continue
            comment_id, name = item.get("id"), item.get("name")
            timestamp, text = item.get("time"), item.get("text")
            if (
                isinstance(comment_id, str) and len(comment_id) <= 64
                and isinstance(name, str) and len(name) <= 32
                and isinstance(timestamp, str) and len(timestamp) <= 40
                and isinstance(text, str) and 0 < len(text.strip()) <= 2000
            ):
                merged[comment_id] = {
                    "id": comment_id, "name": name, "time": timestamp, "text": text,
                }
        self.collab_comments = sorted(merged.values(), key=lambda item: item.get("time", ""))[-500:]
        self._render_collaboration_comments()
        return self.collab_comments

    def _render_collaboration_comments(self):
        if not hasattr(self, "collab_comment_list"):
            return
        self.collab_comment_list.clear()
        for comment in self.collab_comments:
            self.collab_comment_list.addItem(
                f"{comment['time']}  {comment['name']}\n{comment['text']}"
            )
        self.collab_comment_list.scrollToBottom()

    def add_collaboration_comment(self):
        if not self.collab_client:
            raise ValueError("Join or host a shared session before sending comments.")
        text = self.collab_comment_input.toPlainText().strip()
        if not text:
            raise ValueError("Write a comment first.")
        if len(text) > 2000:
            raise ValueError("Comments are limited to 2,000 characters.")
        comment = {
            "id": uuid.uuid4().hex,
            "name": self.collab_name,
            "time": datetime.now().astimezone().isoformat(timespec="minutes"),
            "text": text,
        }
        self.collab_comment_input.clear()
        self._add_collaboration_comment(comment)
        self._send_collaboration_event({"type": "comment", "comment": comment})

    def _add_collaboration_comment(self, comment):
        if not isinstance(comment, dict):
            return
        comment_id = comment.get("id")
        name, text, timestamp = comment.get("name"), comment.get("text"), comment.get("time")
        if (
            not isinstance(comment_id, str) or len(comment_id) > 64
            or not isinstance(name, str) or len(name) > 32
            or not isinstance(text, str) or not text.strip() or len(text) > 2000
            or not isinstance(timestamp, str) or len(timestamp) > 40
        ):
            self.statusBar().showMessage("Ignored an invalid shared comment.", 5000)
            return
        if any(existing["id"] == comment_id for existing in self.collab_comments):
            return
        self.collab_comments.append({
            "id": comment_id, "name": name, "time": timestamp, "text": text,
        })
        self.collab_comments = self.collab_comments[-500:]
        self._render_collaboration_comments()
        self.autosave_timer.start()

    def _apply_shared_session(self, data):
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("df"), str)
            or len(data["df"]) > MAX_MESSAGE_BYTES
            or not isinstance(data.get("err"), dict)
            or not isinstance(data.get("calc"), dict)
            or not isinstance(data.get("series"), list)
            or len(data["series"]) > 50
            or len(data["err"]) > 256
            or len(data["calc"]) > 256
            or not all(isinstance(k, str) and isinstance(v, str) for k, v in data["err"].items())
            or not all(isinstance(k, str) and isinstance(v, str) for k, v in data["calc"].items())
            or not all(
                isinstance(item, dict)
                and all(isinstance(item.get(key, ""), str) for key in ("x", "y", "xe", "ye", "model", "guess"))
                and all(len(item.get(key, "")) <= 2000 for key in ("x", "y", "xe", "ye", "model", "guess"))
                for item in data["series"]
            )
            or not isinstance(data.get("text", ["", "", ""]), list)
            or len(data.get("text", ["", "", ""])) > 3
            or not all(isinstance(value, str) and len(value) <= 2000 for value in data.get("text", []))
            or any(
                not isinstance(data.get(key, ""), str) or len(data.get(key, "")) > 10000
                for key in ("theory", "quantities", "extrapolate")
            )
        ):
            raise ValueError("The collaborator sent an invalid shared dataset.")
        data = dict(data, comments=self._merge_collaboration_comments(data.get("comments", [])))
        self._applying_shared_state = True
        try:
            self.apply_session_data(data, announce=False)
        except Exception as error:
            raise ValueError(f"Could not apply the collaborator's dataset: {error}") from error
        finally:
            self._applying_shared_state = False

    def _show_shared_state_conflict(self, revision, data):
        box = W.QMessageBox(self)
        box.setWindowTitle("Shared file changed")
        box.setIcon(W.QMessageBox.Icon.Warning)
        box.setText("Your local edits conflict with a newer shared version.")
        box.setInformativeText(
            "Keep my changes publishes your current file over the latest shared version. "
            "Use shared version replaces your local file with the latest version."
        )
        keep = box.addButton("Keep my changes", W.QMessageBox.ButtonRole.AcceptRole)
        use_shared = box.addButton("Use shared version", W.QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(use_shared)
        box.setEscapeButton(use_shared)
        box.exec()
        self.collab_revision = revision
        self.collab_ready = True
        self.collab_pending = None
        if box.clickedButton() is keep:
            self.collab_dirty = True
            self.collab_send_timer.start(0)
        elif box.clickedButton() is use_shared:
            self.collab_dirty = False
            try:
                self._apply_shared_session(data)
            except ValueError as error:
                self.statusBar().showMessage(str(error), 7000)

    def handle_collaboration_message(self, message):
        kind = message.get("type")
        sender = message.get("origin", message.get("id", ""))
        if kind == "session_ended":
            self.collab_status.setText("Session ended by host.")
            self._stop_collaboration(announce=False)
            return
        if kind == "hello":
            peer_id, name = message.get("id"), message.get("name")
            if not isinstance(peer_id, str) or peer_id == self.collab_id:
                return
            self.remote_peers[peer_id] = {
                "name": " ".join(str(name).split())[:32], "selection": None,
                "last_seen": time.monotonic(),
            }
            self._refresh_collaboration_peers()
            if self.collab_is_host:
                self._send_collaboration_event({
                    "type": "state", "target": peer_id, "revision": self.collab_revision,
                    "origin": self.collab_id, "data": self.session_data(),
                })
        elif kind == "presence":
            peer_id, name = message.get("id"), message.get("name")
            if not isinstance(peer_id, str) or peer_id == self.collab_id:
                return
            selection = message.get("selection")
            if (
                not isinstance(selection, list) or len(selection) != 2
                or not all(isinstance(value, int) for value in selection)
            ):
                selection = None
            self.remote_peers[peer_id] = {
                "name": " ".join(str(name).split())[:32], "selection": selection,
                "tab": str(message.get("tab", ""))[:32], "last_seen": time.monotonic(),
            }
            self._refresh_collaboration_peers()
            self.model.layoutChanged.emit()
        elif kind == "peer_left":
            self.remote_peers.pop(message.get("id"), None)
            self._refresh_collaboration_peers()
            self.model.layoutChanged.emit()
        elif kind == "comment":
            self._add_collaboration_comment(message.get("comment"))
        elif kind == "proposal" and self.collab_is_host:
            peer_id = message.get("origin")
            revision = message.get("base_revision")
            data = message.get("data")
            if not isinstance(peer_id, str) or not isinstance(revision, int) or not isinstance(data, dict):
                self.statusBar().showMessage("Ignored an invalid shared edit.", 5000)
                return
            if revision != self.collab_revision:
                self._send_collaboration_event({
                    "type": "state", "target": peer_id, "conflict": True,
                    "revision": self.collab_revision, "origin": self.collab_id,
                    "data": self.session_data(),
                })
                return
            try:
                data = dict(data)
                data["comments"] = self._merge_collaboration_comments(data.get("comments", [])) or self.collab_comments
                self._apply_shared_session(data)
            except Exception as error:
                self.statusBar().showMessage(f"Rejected shared edit: {error}", 7000)
                return
            self.collab_revision += 1
            self.collab_dirty = False
            self._send_collaboration_event({
                "type": "state", "revision": self.collab_revision,
                "origin": peer_id, "data": self.session_data(),
            })
        elif kind == "state":
            target = message.get("target")
            if target and target != self.collab_id:
                return
            revision, data = message.get("revision"), message.get("data")
            if not isinstance(revision, int) or not isinstance(data, dict):
                self.statusBar().showMessage("Ignored an invalid shared update.", 5000)
                return
            if message.get("conflict"):
                self._show_shared_state_conflict(revision, data)
                return
            if not self.collab_ready:
                if self.collab_dirty:
                    self._show_shared_state_conflict(revision, data)
                else:
                    self.collab_revision = revision
                    self.collab_ready = True
                    try:
                        self._apply_shared_session(data)
                    except ValueError as error:
                        self.statusBar().showMessage(str(error), 7000)
                return
            if sender == self.collab_id and self.collab_pending is not None:
                current = json.dumps(self.session_data(), sort_keys=True, separators=(",", ":"))
                self.collab_revision = revision
                pending = self.collab_pending
                self.collab_pending = None
                if current != pending["encoded"]:
                    self._merge_collaboration_comments(data.get("comments", []))
                    self.collab_dirty = True
                    self.collab_send_timer.start(0)
                else:
                    self.collab_dirty = False
                    self._apply_shared_session(data)
                return
            if self.collab_pending is not None and revision == self.collab_revision:
                return
            if self.collab_dirty or self.collab_pending is not None:
                self._show_shared_state_conflict(revision, data)
                return
            if revision > self.collab_revision:
                self.collab_revision = revision
                try:
                    self._apply_shared_session(data)
                except ValueError as error:
                    self.statusBar().showMessage(str(error), 7000)

    def end_collaboration(self, confirm=True):
        if not self.collab_client:
            self.collab_status.setText("Not sharing")
            return
        if confirm and W.QMessageBox.question(
            self, "End shared session", "Disconnect everyone from this shared session?",
            W.QMessageBox.StandardButton.Yes | W.QMessageBox.StandardButton.No,
        ) != W.QMessageBox.StandardButton.Yes:
            return
        self._stop_collaboration(announce=True)

    def _stop_collaboration(self, announce):
        client, self.collab_client = self.collab_client, None
        if client:
            if announce and not self.collab_is_host:
                try:
                    client.send({"type": "peer_left", "id": self.collab_id})
                except ValueError as error:
                    self.statusBar().showMessage(str(error), 5000)
            client.stop(end_session=announce and self.collab_is_host)
            client.wait(5000)
        self.collab_is_host = False
        self.collab_ready = False
        self.collab_pending = None
        self.collab_dirty = False
        self.remote_peers.clear()
        self.collab_invite_code = ""
        self._refresh_collaboration_peers()
        if announce:
            self.collab_status.setText("Session ended.")
        self.model.layoutChanged.emit()

    def closeEvent(self, event):
        self.again = False
        if self.job:
            self.job.wait()
        self._stop_collaboration(announce=True)
        self.autosave()
        event.accept()

    # ---- state and undo ----
    def state(self):
        return self.df.copy(), dict(self.err), dict(self.calc), [dict(s) for s in self.series]

    def restore(self, s):
        self.df, self.err, self.calc, self.series = s[0].copy(), dict(s[1]), dict(s[2]), [dict(d) for d in s[3]]
        self.refresh()

    def change(self, fn):
        before = self.state()
        try:
            fn(); self.recalculate()
        except Exception as e:
            self.restore(before); W.QMessageBox.warning(self, "Not changed", str(e)); return
        self.undo_stack = self.undo_stack[-49:] + [before]; self.redo_stack.clear(); self.refresh()
        self.autosave_timer.start()
        self.schedule_collaboration_state()

    def undo(self):
        if self.undo_stack:
            self.redo_stack.append(self.state()); self.restore(self.undo_stack.pop())
            self.schedule_collaboration_state()

    def redo(self):
        if self.redo_stack:
            self.undo_stack.append(self.state()); self.restore(self.redo_stack.pop())
            self.schedule_collaboration_state()

    def numbers(self, col):
        return pd.to_numeric(self.df[col], errors="coerce").to_numpy(float)

    def recalculate(self):
        for name, src in self.calc.items():
            expr = parse(src)
            names = sorted(map(str, expr.free_symbols))
            missing = [n for n in names if n not in self.df.columns]
            if missing:
                raise ValueError(f"{name} needs column(s): {', '.join(missing)}")
            vals, n = [self.numbers(k) for k in names], len(self.df)
            self.df[name] = evaluate(expr, names, vals, n)
            used = [k for k in names if k in self.err]
            if used:
                var = sum((evaluate(sp.diff(expr, sp.Symbol(k)), names, vals, n) * self.numbers(self.err[k])) ** 2
                          for k in used)
                self.df[name + "_err"] = np.sqrt(var); self.err[name] = name + "_err"

    def refresh(self):
        self.model.beginResetModel(); self.model.endResetModel()
        if hasattr(self, "data_summary"):
            numeric = int(sum(pd.api.types.is_numeric_dtype(self.df[col]) for col in self.df.columns))
            self.data_summary.setText(
                f"{len(self.df):,} rows · {len(self.df.columns):,} columns · {numeric:,} numeric"
            )
        i = max(self.which.currentIndex(), 0)
        self.which.blockSignals(True); self.which.clear()
        self.which.addItems([f"{n + 1}: {s['y']} vs {s['x']}" for n, s in enumerate(self.series)])
        self.which.setCurrentIndex(min(i, len(self.series) - 1)); self.which.blockSignals(False)
        self.populate_operation_columns()
        self.show_series(); self.draw_fits()

    # ---- editing ----
    def put(self, r, c, text):
        col = self.df.columns[c]
        if col in self.calc:
            return
        if not pd.api.types.is_numeric_dtype(self.df[col]):
            self.df[col] = self.df[col].astype(object)
        try:
            value = float(text) if text.strip() else np.nan
        except ValueError:
            value, self.df[col] = text, self.df[col].astype(object)
        self.df.iat[r, c] = value

    def paste(self):
        rows = [line.split("\t") for line in W.QApplication.clipboard().text().rstrip("\n").split("\n")]
        at = self.table.currentIndex()
        r0, c0 = max(at.row(), 0), max(at.column(), 0)

        def do():
            while len(self.df) < r0 + len(rows):
                self.add_row()
            for r, row in enumerate(rows):
                for c, text in enumerate(row[: len(self.df.columns) - c0]):
                    self.put(r0 + r, c0 + c, text)
        self.change(do)

    def add_row(self):
        self.df = self.df.reindex(range(len(self.df) + 1))

    def sort(self, k):
        col = self.df.columns[k]
        up = not self.df[col].is_monotonic_increasing if pd.api.types.is_numeric_dtype(self.df[col]) else True
        self.change(lambda: setattr(self, "df", self.df.sort_values(col, ascending=up, kind="stable",
                                                                    ignore_index=True)))

    def delete_rows(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        self.change(lambda: setattr(self, "df", self.df.drop(index=rows).reset_index(drop=True)))

    def column(self):
        k = self.table.currentIndex().column()
        if k < 0:
            raise ValueError("Click a cell in the column first.")
        return self.df.columns[k]

    def add_calc(self):
        text, ok = W.QInputDialog.getText(self, "Calculated column", "name = formula, e.g. v = d/t")
        if ok:
            name, _, src = text.partition("=")

            def do():
                new = ident(name)
                if new in self.df.columns or not src.strip():
                    raise ValueError("Give a new name and a formula.")
                self.calc[new] = src.strip()
            self.change(do)

    def set_error(self):
        col = self.column()
        choice, ok = W.QInputDialog.getItem(self, "Error column", f"Error of {col}:",
                                            ["(none)", *[c for c in self.df.columns if c != col]], editable=False)
        if ok:
            self.change(lambda: self.err.pop(col, None) if choice == "(none)" else self.err.update({col: choice}))

    def rename(self):
        old = self.column()
        text, ok = W.QInputDialog.getText(self, "Rename", "New name:", text=old)
        new = ident(text)
        if not ok or new == old:
            return

        def do():
            if new in self.df.columns:
                raise ValueError("That name is already used.")
            sw = lambda v: new if v == old else v
            self.df.rename(columns={old: new}, inplace=True)
            self.err = {sw(k): sw(v) for k, v in self.err.items()}
            self.calc = {sw(k): re.sub(rf"\b{old}\b", new, v) for k, v in self.calc.items()}
            for s in self.series:
                for key in ("x", "y", "xe", "ye"):
                    s[key] = sw(s[key])
        self.change(do)

    def delete_column(self):
        col = self.column()

        def do():
            users = [k for k, v in self.calc.items() if k != col and col in map(str, parse(v).free_symbols)]
            if users or len(self.df.columns) == 1:
                raise ValueError(f"{col} is still needed.")
            self.df.drop(columns=col, inplace=True); self.calc.pop(col, None)
            self.err = {k: v for k, v in self.err.items() if col not in (k, v)}
            self.series = [s for s in self.series if col not in (s["x"], s["y"])]
            for s in self.series:
                for key in ("xe", "ye"):
                    s[key] = "" if s[key] == col else s[key]
        self.change(do)

    def populate_operation_columns(self):
        if not hasattr(self, "operation_y"):
            return
        columns = list(self.df.columns)
        selected = self.series[self.which.currentIndex()] if self.series and self.which.currentIndex() >= 0 else {}
        for box, preferred in ((self.operation_y, selected.get("y")), (self.operation_x, selected.get("x"))):
            current = box.currentText()
            box.blockSignals(True)
            box.clear()
            box.addItems(columns)
            if current in columns:
                box.setCurrentText(current)
            elif preferred in columns:
                box.setCurrentText(preferred)
            box.blockSignals(False)

    def run_selected_column_operation(self):
        target, coordinate = self.operation_y.currentText(), self.operation_x.currentText()
        if not target or not coordinate:
            self.analysis_output.setPlainText("Load data with numeric columns first.")
            return
        action = {
            "Derivative": "derivative",
            "Second derivative": "second_derivative",
            "Running integral": "integral",
            "Smoothed": "smooth",
            "Row differences": "difference",
        }[self.operation_action.currentText()]
        try:
            name, values = column_operation_values(
                action, self.numbers(coordinate), self.numbers(target), self.operation_window.value()
            )
            base, column_name, suffix = f"{target}_{name}", f"{target}_{name}", 2
            while column_name in self.df.columns:
                column_name, suffix = f"{base}_{suffix}", suffix + 1
            self.change(lambda: self.df.__setitem__(column_name, values))
            self.analysis_output.setPlainText(f"Created column: {column_name}")
        except Exception as e:
            self.analysis_output.setPlainText(f"Column operation failed:\n{e}")

    def add_graph_annotation(self):
        try:
            if self.which.currentIndex() < 0:
                raise ValueError("Add a data series on the Graph tab first.")
            if not self.annotation_text.text().strip():
                raise ValueError("Enter annotation text.")
            xvalue = float(self.annotation_x.text())
            data, _ = self.arrays(self.series[self.which.currentIndex()])
            x, y = data[0], data[1]
            if x is None or y is None or not x.min() <= xvalue <= x.max():
                raise ValueError("Annotation X must be within the selected series.")
            order = np.argsort(x, kind="stable")
            yvalue = float(np.interp(xvalue, x[order], y[order]))
            self.annotations.append((xvalue, yvalue, self.annotation_text.text().strip()))
            self.draw()
            self.analysis_output.setPlainText(f"Added annotation at X = {xvalue:g}.")
        except Exception as e:
            self.analysis_output.setPlainText(f"Could not add annotation:\n{e}")

    def clear_graph_annotations(self):
        self.annotations.clear()
        self.draw()

    def clear_graph_tangents(self):
        self.tangents.clear()
        self.draw()

    def run_selected_analysis(self):
        index = self.which.currentIndex()
        if index < 0:
            self.analysis_output.setPlainText("Add a data series on the Graph tab first.")
            return
        data, _ = self.arrays(self.series[index])
        x, y = data[0], data[1]
        if x is None or y is None:
            self.analysis_output.setPlainText("The selected series needs numeric X and Y columns.")
            return
        try:
            if bool(self.analysis_from.text().strip()) != bool(self.analysis_to.text().strip()):
                raise ValueError("Enter both ends of the X range, or leave both empty.")
            if self.analysis_from.text().strip():
                lo, hi = float(self.analysis_from.text()), float(self.analysis_to.text())
                if lo > hi:
                    raise ValueError("The range start must not exceed its end.")
                keep = (x >= lo) & (x <= hi)
                x, y = x[keep], y[keep]
            action = self.analysis_action.currentText()
            value = float(self.analysis_value.text()) if self.analysis_value.text().strip() else None
            result = analyze(action, x, y, value, detrend=self.fft_detrend.isChecked())
            self.analysis_output.setPlainText(result["text"])
            self.draw_analysis_result(result.get("plot"), x, y)
        except Exception as e:
            self.analysis_output.setPlainText(f"Analysis failed:\n{e}")
            self.analysis_figure.clear()
            self.analysis_canvas.hide()
            self.analysis_canvas.draw_idle()

    def draw_analysis_result(self, plot, x, y):
        self.analysis_canvas.setVisible(plot is not None)
        if plot is None:
            return
        self.analysis_figure.clear()
        ax = self.analysis_figure.subplots()
        kind, a, b, extra = plot
        if kind == "histogram":
            edges = extra
            ax.hist(y, bins=edges, color=COLORS[0], edgecolor="white")
            ax.set_xlabel("Y")
            ax.set_ylabel("Count")
            ax.set_title("Histogram")
        elif kind == "fft":
            ax.plot(a, b, color=COLORS[0])
            ax.set_xlabel("Frequency")
            ax.set_ylabel("Amplitude")
            ax.set_title("FFT")
        elif kind == "tangent":
            ax.scatter(x, y, s=18, color=COLORS[0], label="Data")
            ax.plot(a, b, "--", color=COLORS[1], label="Local tangent")
            ax.scatter([extra[0]], [extra[1]], marker="D", color=COLORS[1])
            ax.set_xlabel(self.xlab.text() or "X")
            ax.set_ylabel(self.ylab.text() or "Y")
            ax.legend(frameon=False)
        self.analysis_figure.tight_layout()
        self.analysis_canvas.draw_idle()

    # ---- series ----
    def show_series(self, *_):
        i, cols = self.which.currentIndex(), list(self.df.columns)
        s = self.series[i] if i >= 0 else dict(x=cols[0], y=cols[-1], xe="", ye="", model="", guess="")
        if hasattr(self, "analysis_series_label"):
            self.analysis_series_label.setText(
                f"Using series {i + 1}: {s['y']} vs {s['x']}" if i >= 0
                else "Choose a series on the Graph tab."
            )
        for key, box in self.boxes.items():
            box.clear(); box.addItems((["(none)"] if key.endswith("e") else []) + cols)
            box.setCurrentText(s[key] or "(none)")
        self.formula.setText(s["model"]); self.start.setText(s["guess"])
        preset = next((k for k, v in MODELS.items() if v == s["model"]), "Custom" if s["model"] else "(no fit)")
        self.pick.setCurrentText(preset)

    def from_form(self):
        get = lambda k: "" if self.boxes[k].currentText() == "(none)" else self.boxes[k].currentText()
        s = {k: get(k) for k in self.boxes}
        s["xe"] = s["xe"] or self.err.get(s["x"], "")
        s["ye"] = s["ye"] or self.err.get(s["y"], "")
        return dict(s, model=self.formula.text().strip(), guess=self.start.text())

    def apply(self):
        i = self.which.currentIndex()

        def do():
            if i < 0:
                self.series.append(self.from_form())
            else:
                self.series[i] = self.from_form()
        self.change(do)

    def add_series(self):
        self.change(lambda: self.series.append(self.from_form()))
        self.which.setCurrentIndex(len(self.series) - 1)

    def remove_series(self):
        i = self.which.currentIndex()
        if i >= 0:
            self.change(lambda: self.series.pop(i))

    def arrays(self, s):
        cols = [self.numbers(s[k]) if s[k] else None for k in ("x", "y", "xe", "ye")]
        keep = np.all([np.isfinite(c) for c in cols if c is not None], axis=0)
        return [None if c is None else c[keep] for c in cols], np.flatnonzero(keep)

    # ---- fitting and drawing ----
    def draw_fits(self):
        if self.job and self.job.isRunning():
            self.again = True; return
        work = []
        for s in self.series:
            data, rows = self.arrays(s)
            work.append(dict(s, data=data, rows=rows))
        self.job = Job(work); self.job.finished.connect(self.fitted); self.job.start()

    def fitted(self):
        if self.again:
            self.again = False; self.job.wait(); self.draw_fits(); return
        self.results = self.job.out; self.draw(); self.write_results()

    def draw(self):
        self.fig.clear()
        show = self.residuals.isChecked() and any(r["fit"] for r in self.results)
        axes = self.fig.subplots(2 if show else 1, sharex=True, squeeze=False,
                                 gridspec_kw={"height_ratios": [3, 1] if show else [1]})[:, 0]
        ax = axes[0]
        for n, r in enumerate(self.results):
            x, y, xe, ye = r["data"]
            color, F = COLORS[n % len(COLORS)], r["fit"]
            if not len(x):
                continue
            ax.errorbar(x, y, yerr=ye, xerr=xe, fmt="osD^v"[n % 5], color=color, mec="white", capsize=2,
                        label=f"{r['y']}")
            if F:
                xs = np.linspace(x.min(), x.max(), 300)
                ys, e = F["f"](xs, F["p"]), band(F, xs)
                ax.plot(xs, ys, color=color); ax.fill_between(xs, ys - e, ys + e, color=color, alpha=.18, lw=0)
                if show:
                    axes[1].errorbar(x, y - F["f"](x, F["p"]), yerr=ye, fmt="o", color=color, ms=4)
        theory_x = None
        for r in self.results:
            if len(r["data"][0]):
                theory_x = r["data"][0]
                break
        if theory_x is not None:
            xs = np.linspace(theory_x.min(), theory_x.max(), 500)
            for n, line in enumerate(self.theory.toPlainText().splitlines()):
                if ":" not in line:
                    continue
                name, src = (part.strip() for part in line.split(":", 1))
                try:
                    expr = parse(src)
                    names = sorted(str(s) for s in expr.free_symbols)
                    missing = [k for k in names if k != "x"]
                    if missing:
                        raise ValueError("theory formula can only use x")
                    ys = evaluate(expr, names or ["x"], [xs] if names else [xs], len(xs))
                    ax.plot(xs, ys, "--", color=COLORS[n % len(COLORS)], lw=1.2, label=name or "Theory")
                except Exception as e:
                    self.log.setPlainText(self.log.toPlainText() + f"\nTheory line failed: {e}")
        try:
            x0 = float(self.extrapolate.text()) if self.extrapolate.text().strip() else None
        except ValueError:
            x0 = None
        if x0 is not None:
            for n, r in enumerate(self.results):
                F = r["fit"]
                if F:
                    y0 = float(F["f"](np.array([x0]), F["p"])[0])
                    ax.plot([x0], [y0], "D", color=COLORS[n % len(COLORS)],
                            ms=7, label=f"{r['y']} at x={x0:g}")
        for a in axes:
            a.spines[["top", "right"]].set_visible(False); a.tick_params(direction="out"); a.minorticks_on()
        if show:
            axes[1].axhline(0, color="#555", lw=.8); axes[1].set_ylabel("Residual")
        s = self.results[0] if self.results else {"x": "x", "y": "y"}
        ax.set_title(self.title.text(), loc="left", fontweight="bold")
        axes[-1].set_xlabel(self.xlab.text() or s["x"]); ax.set_ylabel(self.ylab.text() or s["y"])
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False).set_draggable(True)
        self.ax = ax
        for x0, y0, text in getattr(self, "annotations", []):
            ax.annotate(text, (x0, y0), xytext=(8, 8), textcoords="offset points",
                        arrowprops=dict(arrowstyle="-", color="#555", lw=.8),
                        fontsize=9)
        for slope, x0, y0 in getattr(self, "tangents", []):
            xs = np.array([ax.get_xlim()[0], ax.get_xlim()[1]])
            ax.plot(xs, y0 + slope*(xs-x0), ":", color="#555", lw=1)
        self.ring, = ax.plot([], [], "o", ms=16, mfc="none", mec="#f5a300", mew=3)
        self.canvas.draw_idle()

    def mark(self, row):
        for r in self.results:
            hit = np.flatnonzero(r["rows"] == row)
            if hit.size:
                self.ring.set_data([r["data"][0][hit[0]]], [r["data"][1][hit[0]]])
                self.canvas.draw_idle(); return

    def hover(self, event):
        if event.inaxes is not getattr(self, "ax", None):
            return
        for r in self.results:
            if not len(r["rows"]):
                continue
            pts = self.ax.transData.transform(np.c_[r["data"][0], r["data"][1]])
            d = np.hypot(*(pts - [event.x, event.y]).T)
            k = int(np.nanargmin(d))
            if d[k] < 8:
                row = int(r["rows"][k])
                if self.table.currentIndex().row() != row:
                    self.table.selectRow(row)
                return

    def write_results(self):
        text, maths = [], []
        for name, src in self.calc.items():
            expr = parse(src)
            maths.append(rf"{sp.latex(sp.Symbol(name))} = {sp.latex(expr)}")
            used = [k for k in sorted(map(str, expr.free_symbols)) if k in self.err]
            if used:
                terms = [rf"(\frac{{\partial {sp.latex(sp.Symbol(name))}}}{{\partial {sp.latex(sp.Symbol(k))}}}"
                         rf"\sigma_{{{sp.latex(sp.Symbol(k))}}})^2" for k in used]
                maths.append(rf"\sigma_{{{sp.latex(sp.Symbol(name))}}} = \sqrt{{{' + '.join(terms)}}}")
        for r in self.results:
            text.append(f"== {r['y']} vs {r['x']} ({len(r['rows'])} points) ==")
            F = r["fit"]
            if not F:
                text.append(r.get("error", "no fit")); continue
            maths.append(rf"y = {sp.latex(F['expr'])}")
            text += [f"  {k} = {pm(v, np.sqrt(max(F['cov'][j, j], 0.0)))}" for j, (k, v) in
                     enumerate(zip(F["names"], F["p"]))]
            for item in self.quantities.toPlainText().split(";"):
                item = item.strip()
                if "=" not in item:
                    continue
                name, src = (part.strip() for part in item.split("=", 1))
                try:
                    value, error, expr = quantity_with_uncertainty(src, F["names"], F["p"], F["cov"])
                    text.append(f"  {name} = {pm(value, error)}")
                    maths.append(rf"{sp.latex(sp.Symbol(name))} = {sp.latex(expr)}")
                except Exception as e:
                    text.append(f"  {name}: could not calculate: {e}")
            if F["weighted"]:
                P = chi2_dist.sf(F["chi"], F["dof"])
                verdict = "poor fit" if P < .05 else "errors may be too large" if P > .95 else "consistent"
                text.append(f"  chi² = {F['chi']:.4g}, dof = {F['dof']}, p = {P:.3g}: {verdict}")
            else:
                text.append("  No errors given, so no chi² verdict.")
        repeated = {}
        for r in self.results:
            F = r["fit"]
            if not F:
                continue
            for j, name in enumerate(F["names"]):
                error = np.sqrt(max(F["cov"][j, j], 0.0))
                if np.isfinite(error) and error > 0:
                    repeated.setdefault(name, []).append((F["p"][j], error))
        if any(len(estimates) >= 2 for estimates in repeated.values()):
            text.append("== Weighted mean of repeated fitted parameters ==")
            for name, estimates in repeated.items():
                if len(estimates) < 2:
                    continue
                values = np.array([v for v, _ in estimates])
                errors = np.array([e for _, e in estimates])
                weights = 1 / errors ** 2
                mean = float(np.sum(weights * values) / np.sum(weights))
                error = float(np.sqrt(1 / np.sum(weights)))
                text.append(f"  {name} = {pm(mean, error)}")
        self.log.setPlainText("\n".join(text))
        self.eq.clear()
        for n, m in enumerate(maths[:8]):
            try:
                MathTextParser("path").parse(f"${m}$"); shown = f"${m}$"
            except ValueError:
                shown = m
            self.eq.text(.02, .96 - n * .12, shown, va="top", fontsize=11, parse_math=shown.startswith("$"))
        self.eq.canvas.draw_idle()

    def compare(self):
        i = self.which.currentIndex()
        if i < 0:
            return
        data, _ = self.arrays(self.series[i])
        rows = []
        for name, src in MODELS.items():
            if src:
                try:
                    F = fit(src, *data)
                    rows.append((F["aic"], f"{name:16} reduced chi² {F['chi'] / F['dof']:.3g}   AIC {F['aic']:.2f}"))
                except Exception:
                    rows.append((np.inf, f"{name:16} could not be fitted"))
        note = "Lower AIC is better. Without errors, chi² is in y units, so compare by AIC.\n\n"
        self.log.setPlainText(note + "\n".join(t for _, t in sorted(rows, key=lambda r: r[0])))
        self.tabs.setCurrentIndex(1)

    # ---- files ----
    def ask(self, save, kind):
        dialog = W.QFileDialog.getSaveFileName if save else W.QFileDialog.getOpenFileName
        return dialog(self, "Fitbench", "", kind)[0]

    def save_path(self, path, suffix):
        if not path:
            return ""
        if not str(path).lower().endswith(suffix):
            path += suffix
        return path

    def load_csv(self, path):
        with open(path, encoding="utf-8-sig", errors="replace") as fh:
            text = fh.read()
        new = parse_csv_text(text)
        names = []
        for c in new.columns:
            base, name, k = ident(c), ident(c), 2
            while name in names:
                name, k = f"{base}_{k}", k + 1
            names.append(name)
        new.columns = names
        converted = convert_dates(new)
        if converted:
            new.rename(columns=converted, inplace=True)
            names = list(new.columns)

        def do():
            if self.example:
                self.df, self.err, self.calc, self.series = new, {}, {}, []
            else:
                add = new.rename(columns={c: f"{c}_file{len(self.df.columns)}" for c in new if c in self.df})
                self.df, new.columns = pd.concat([self.df, add], axis=1), add.columns
            for c in new.columns:
                m = re.match(r"(.+?)_?(err|error|unc)$", c, re.I)
                if m and m[1] in new.columns:
                    self.err[m[1]] = c
            num = [c for c in new.select_dtypes("number").columns if c not in self.err.values()]
            if len(num) > 1:
                x, y = num[:2]
                self.series.append(dict(x=x, y=y, xe=self.err.get(x, ""), ye=self.err.get(y, ""), model="", guess=""))
            self.example = False
        self.change(do)

    example = True

    def open_csv(self):
        if path := self.ask(False, "Data (*.csv *.tsv *.txt)"):
            self.load_csv(path)

    def save_csv(self):
        if path := self.ask(True, "CSV (*.csv)"):
            path = self.save_path(path, ".csv")
            self.df.to_csv(path, index=False)

    def autosave_path(self):
        settings = QtCore.QSettings("Fitbench", "Fitbench")
        folder = Path(settings.value("autosave_folder", str(Path.home() / ".fitbench")))
        folder.mkdir(parents=True, exist_ok=True)
        return folder / "autosave.json"

    def choose_autosave_folder(self):
        folder = W.QFileDialog.getExistingDirectory(self, "Choose Fitbench autosave folder")
        if folder:
            QtCore.QSettings("Fitbench", "Fitbench").setValue("autosave_folder", folder)
            self.autosave_status.setText("Autosave: location changed")
            self.autosave()

    def session_data(self):
        return dict(df=self.df.to_json(orient="split"), err=self.err, calc=self.calc, series=self.series,
                    text=[w.text() for w in (self.title, self.xlab, self.ylab)],
                    theory=self.theory.toPlainText(), quantities=self.quantities.toPlainText(),
                    extrapolate=self.extrapolate.text(), comments=[dict(c) for c in self.collab_comments])

    def apply_session_data(self, d, announce=True):
        self.collab_comments = []
        self._merge_collaboration_comments(d.get("comments", []))
        for w, t in zip((self.title, self.xlab, self.ylab), d.get("text", ["", "", ""])):
            w.setText(t)
        self.theory.setPlainText(d.get("theory", ""))
        self.quantities.setPlainText(d.get("quantities", ""))
        self.extrapolate.setText(d.get("extrapolate", ""))
        df = pd.read_json(io.StringIO(d["df"]), orient="split")
        self.restore((df, d["err"], d["calc"], d["series"]))
        self.example = False
        if announce:
            self.schedule_collaboration_state()

    def autosave(self):
        try:
            with open(self.autosave_path(), "w", encoding="utf-8") as fh:
                json.dump(self.session_data(), fh)
            self.autosave_status.setText("Autosave: saved")
            QtCore.QTimer.singleShot(2500, lambda: self.autosave_status.setText("Autosave: ready"))
        except Exception:
            self.autosave_status.setText("Autosave: unavailable")

    def restore_autosave(self):
        path = self.autosave_path()
        if not path.exists():
            return
        try:
            with open(path, encoding="utf-8") as fh:
                d = json.load(fh)
            self.apply_session_data(d)
        except Exception:
            pass

    def save_session(self):
        if path := self.ask(True, "Session (*.json)"):
            path = self.save_path(path, ".json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(self.session_data(), fh)

    def open_session(self):
        if path := self.ask(False, "Session (*.json)"):
            with open(path, encoding="utf-8") as fh:
                d = json.load(fh)
            self.apply_session_data(d)

    def report(self, path=None):
        if not (path := path or self.ask(True, "PDF (*.pdf)")):
            return
        path = self.save_path(path, ".pdf")
        with PdfPages(path) as pdf:
            pdf.savefig(self.fig); pdf.savefig(self.eq); pdf.savefig(self.analysis_figure)
            analysis_lines = self.analysis_output.toPlainText().splitlines()
            if analysis_lines:
                page = Figure(figsize=(8.27, 11.69))
                page.text(.08, .95, "Analysis\n\n" + "\n".join(analysis_lines), va="top",
                          family="monospace", fontsize=10, parse_math=False)
                pdf.savefig(page)
            lines = self.log.toPlainText().split("\n")
            for start in range(0, len(lines), 55):
                page = Figure(figsize=(8.27, 11.69))
                page.text(.08, .95, "\n".join(lines[start:start + 55]), va="top", family="monospace", fontsize=9,
                          parse_math=False)
                pdf.savefig(page)


matplotlib.rcParams.update({"font.size": 9, "font.family": "sans-serif"})

if __name__ == "__main__":
    app = W.QApplication(sys.argv)
    window = App(); window.show()
    sys.exit(app.exec())
