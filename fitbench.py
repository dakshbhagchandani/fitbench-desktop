"""Fitbench desktop: CSV tables, fitting with uncertainties, journal-style figures."""
import io, json, re, sys
import csv
from pathlib import Path
import numpy as np, pandas as pd, sympy as sp, matplotlib
from scipy.optimize import least_squares
from scipy.stats import chi2 as chi2_dist
from sympy.parsing.sympy_parser import parse_expr, standard_transformations, convert_xor
from PySide6 import QtCore, QtGui, QtWidgets as W
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as Canvas, NavigationToolbar2QT as Toolbar
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.mathtext import MathTextParser

COLORS = ["#e64b35", "#3c5488", "#00a087", "#4dbbd5", "#f39b7f", "#7e6148"]
FUNCS = {n: getattr(sp, n) for n in "sin cos tan asin acos atan sinh cosh tanh exp log sqrt Abs".split()}
MODELS = {"(no fit)": "", "Line": "m*x + c", "Through origin": "m*x", "Quadratic": "a*x^2 + b*x + c",
          "Power": "A*x^n", "Exponential": "A*exp(k*x)", "Gaussian": "A*exp(-(x-mu)^2/(2*s^2)) + c",
          "Sine": "A*sin(w*x + p) + c"}
HELP = """1. File > Open CSV. Opening more files adds their columns beside the first.
2. Data menu: calculated columns (errors are propagated), error columns, rename, delete.
3. Pick X, Y, errors and a model, then press Plot and fit.
Table: type to edit, arrows to move, Ctrl/Cmd+V pastes a block, click a header to sort.
Hover a row or a point to find its partner. Drag the divider to resize. Undo: Ctrl/Cmd+Z."""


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


def band(r, xs):
    grads = []
    for j, v in enumerate(r["p"]):
        h = 1e-6 * (abs(v) or 1)
        q = r["p"].copy(); q[j] += h
        grads.append((r["f"](xs, q) - r["f"](xs, r["p"])) / h)
    G = np.array(grads)
    return np.sqrt(np.abs(np.einsum("ik,ij,jk->k", G, r["cov"], G)))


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
        frame[c] = pd.to_numeric(frame[c].astype(str).str.replace(",", ".", regex=False), errors="coerce")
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
        self.annotations, self.tangents = [], []
        L = np.arange(1, 7) * 0.2
        self.df = pd.DataFrame({"L": L, "L_err": 0.02, "T": [.91, 1.26, 1.56, 1.78, 2.02, 2.19], "T_err": 0.02})
        self.df["T_sq"] = self.df["T"] ** 2
        self.err, self.calc = {"L": "L_err", "T": "T_err"}, {"T_sq": "T^2"}
        self.series = [dict(x="L", y="T_sq", xe="L_err", ye="T_sq_err", model=MODELS["Line"], guess="")]
        self.undo_stack, self.redo_stack, self.results, self.job, self.again = [], [], [], None, False

        self.recalculate()
        self.model = Model(self)
        self.table = W.QTableView(); self.table.setModel(self.model); self.table.setMouseTracking(True)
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
        form = W.QGridLayout()
        fields = [("Series", self.which), ("X", self.boxes["x"]), ("Y", self.boxes["y"]), ("X error", self.boxes["xe"]),
                  ("Y error", self.boxes["ye"]), ("Model", self.pick), ("Formula", self.formula),
                  ("Guesses", self.start), ("Title", self.title), ("X label", self.xlab), ("Y label", self.ylab)]
        for n, (label, widget) in enumerate(fields):
            form.addWidget(W.QLabel(label), n // 2, 2 * (n % 2)); form.addWidget(widget, n // 2, 2 * (n % 2) + 1)
        form.addWidget(W.QLabel("Theory lines"), 6, 0)
        form.addWidget(self.theory, 6, 1)
        form.addWidget(W.QLabel("Quantities"), 6, 2)
        form.addWidget(self.quantities, 6, 3)
        form.addWidget(W.QLabel("Extrapolate x"), 7, 0)
        form.addWidget(self.extrapolate, 7, 1)
        buttons = W.QHBoxLayout()
        for text, fn in [("Plot and fit", self.apply), ("Add series", self.add_series),
                         ("Remove series", self.remove_series), ("Compare models", self.compare)]:
            b = W.QPushButton(text); b.clicked.connect(fn); buttons.addWidget(b)
        buttons.addWidget(self.residuals); self.residuals.toggled.connect(lambda _: self.draw())
        graph = W.QWidget(); lay = W.QVBoxLayout(graph); lay.addLayout(form); lay.addLayout(buttons)
        lay.addWidget(Toolbar(self.canvas, self)); lay.addWidget(self.canvas, 1)

        self.log = W.QPlainTextEdit(readOnly=True)
        self.eq = Figure(); results = W.QSplitter(QtCore.Qt.Vertical)
        results.addWidget(Canvas(self.eq)); results.addWidget(self.log)
        helpbox = W.QPlainTextEdit(HELP, readOnly=True)
        self.tabs = W.QTabWidget()
        for widget, name in [(graph, "Graph"), (results, "Results"), (helpbox, "Help")]:
            self.tabs.addTab(widget, name)
        split = W.QSplitter(); split.addWidget(self.table); split.addWidget(self.tabs)
        split.setSizes([500, 800]); self.setCentralWidget(split)
        self.autosave_status = W.QLabel("Autosave: ready")
        self.statusBar().addPermanentWidget(self.autosave_status)
        self.table_limit = 5000
        self.menus(); self.refresh()
        self.autosave_timer = QtCore.QTimer(self)
        self.autosave_timer.setInterval(2000)
        self.autosave_timer.setSingleShot(True)
        self.autosave_timer.timeout.connect(self.autosave)
        for widget in (self.title, self.xlab, self.ylab, self.extrapolate,
                       self.theory, self.quantities):
            signal = widget.textChanged if hasattr(widget, "textChanged") else None
            if signal is not None:
                signal.connect(lambda *_: self.autosave_timer.start())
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
                         ("Delete selected rows", self.delete_rows, ""),
                         ("Derivative…", lambda: self.column_operation("derivative"), ""),
                         ("Second derivative…", lambda: self.column_operation("second_derivative"), ""),
                         ("Running integral…", lambda: self.column_operation("integral"), ""),
                         ("Smoothed column…", lambda: self.column_operation("smooth"), ""),
                         ("Row differences…", lambda: self.column_operation("difference"), "")],
                "Analysis": [("Statistics", lambda: self.run_analysis("statistics"), ""),
                             ("Histogram", lambda: self.run_analysis("histogram"), ""),
                             ("FFT", lambda: self.run_analysis("fft"), ""),
                             ("Integral", lambda: self.run_analysis("integral"), ""),
                             ("Interpolate", lambda: self.run_analysis("interpolate"), ""),
                             ("Tangent", lambda: self.run_analysis("tangent"), ""),
                             ("Add annotation", lambda: self.run_analysis("annotation"), ""),
                             ("Clear annotations", lambda: self.run_analysis("clear_annotations"), ""),
                             ("Clear tangents", lambda: self.run_analysis("clear_tangents"), "")]}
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

    def closeEvent(self, event):
        self.again = False
        if self.job:
            self.job.wait()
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

    def undo(self):
        if self.undo_stack:
            self.redo_stack.append(self.state()); self.restore(self.undo_stack.pop())

    def redo(self):
        if self.redo_stack:
            self.undo_stack.append(self.state()); self.restore(self.redo_stack.pop())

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
        i = max(self.which.currentIndex(), 0)
        self.which.blockSignals(True); self.which.clear()
        self.which.addItems([f"{n + 1}: {s['y']} vs {s['x']}" for n, s in enumerate(self.series)])
        self.which.setCurrentIndex(min(i, len(self.series) - 1)); self.which.blockSignals(False)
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

    def column_operation(self, operation):
        col = self.column()
        x_items = ["(row number)", *[c for c in self.df.columns if c != col]]
        xcol, ok = W.QInputDialog.getItem(self, "Column operation", "Order/coordinate column:",
                                          x_items, 0, False)
        if not ok:
            return
        window = 3
        if operation == "smooth":
            text, ok = W.QInputDialog.getText(self, "Smoothed column", "Window points:", text="3")
            if not ok:
                return
            try:
                window = max(2, int(text))
            except ValueError:
                raise ValueError("window must be a whole number")

        def do():
            y = self.numbers(col)
            x = np.arange(len(y), dtype=float) if xcol == "(row number)" else self.numbers(xcol)
            finite = np.isfinite(x) & np.isfinite(y)
            xf, yf = x[finite], y[finite]
            order = np.argsort(xf)
            xf, yf = xf[order], yf[order]
            if operation == "derivative":
                values = np.gradient(yf, xf) if len(yf) > 1 else np.zeros_like(yf)
                name = f"{col}_derivative"
            elif operation == "second_derivative":
                first = np.gradient(yf, xf) if len(yf) > 1 else np.zeros_like(yf)
                values = np.gradient(first, xf) if len(yf) > 1 else np.zeros_like(yf)
                name = f"{col}_second_derivative"
            elif operation == "integral":
                values = np.concatenate([[0.0], np.cumsum((yf[:-1] + yf[1:]) * np.diff(xf) / 2)]) if len(yf) > 1 else np.zeros_like(yf)
                name = f"{col}_integral"
            elif operation == "smooth":
                kernel = np.ones(window) / window
                values = np.convolve(yf, kernel, mode="same")
                name = f"{col}_smooth_{window}"
            else:
                values = np.concatenate([[np.nan], np.diff(yf)])
                name = f"{col}_difference"
            base = name
            k = 2
            while name in self.df.columns:
                name, k = f"{base}_{k}", k + 1
            result = pd.Series(np.nan, index=self.df.index)
            result.iloc[np.flatnonzero(finite)[order]] = values
            self.df[name] = result
        self.change(do)

    def run_analysis(self, action):
        i = self.which.currentIndex()
        if i < 0:
            raise ValueError("Add or select a data series first.")
        s = self.series[i]
        data, _ = self.arrays(s)
        x, y = data[0], data[1]
        if x is None or y is None or len(x) == 0:
            raise ValueError("The selected series has no numeric points.")
        order = np.argsort(x)
        x, y = x[order], y[order]
        text = ""
        if action == "statistics":
            text = (f"n = {len(y)}\nmean = {np.mean(y):.8g}\nmedian = {np.median(y):.8g}\n"
                    f"minimum = {np.min(y):.8g}\nmaximum = {np.max(y):.8g}\n"
                    f"standard deviation = {np.std(y, ddof=1) if len(y)>1 else 0:.8g}\n"
                    f"standard error = {np.std(y, ddof=1)/np.sqrt(len(y)) if len(y)>1 else 0:.8g}")
        elif action == "histogram":
            counts, edges = np.histogram(y, bins="auto")
            text = "Histogram\n" + "\n".join(f"[{edges[j]:.8g}, {edges[j+1]:.8g})  {counts[j]}" for j in range(len(counts)))
        elif action == "fft":
            spacing = float(np.median(np.diff(x))) if len(x) > 1 else 1.0
            values = np.abs(np.fft.rfft(y - np.mean(y)))
            freqs = np.fft.rfftfreq(len(y), d=spacing if spacing > 0 else 1.0)
            text = "Frequency\tAmplitude\n" + "\n".join(f"{f:.8g}\t{a:.8g}" for f, a in zip(freqs, values))
        elif action == "integral":
            text = f"Trapezoidal integral = {np.trapz(y, x):.10g}"
        elif action == "interpolate":
            value, ok = W.QInputDialog.getDouble(self, "Interpolate", "x value:", float(np.median(x)),
                                                 float(np.min(x)), float(np.max(x)), 8)
            if ok:
                text = f"Interpolated y at x={value:.8g}: {np.interp(value, x, y):.10g}"
        elif action == "tangent":
            value, ok = W.QInputDialog.getDouble(self, "Tangent", "x value:", float(np.median(x)),
                                                 float(np.min(x)), float(np.max(x)), 8)
            if ok:
                nearest = np.argsort(np.abs(x-value))[:min(5, len(x))]
                co = np.polyfit(x[nearest], y[nearest], 1)
                intercept = co[1] - co[0]*value
                text = f"Tangent at x={value:.8g}: y = {co[0]:.8g}*(x-{value:.8g}) + {np.polyval(co,value):.8g}"
                self.tangents.append((co[0], value, float(np.polyval(co, value))))
                self.draw()
        elif action == "annotation":
            value, ok = W.QInputDialog.getText(self, "Annotation", "Text:")
            if ok and value.strip():
                if not hasattr(self, "annotations"):
                    self.annotations = []
                xvalue, ok2 = W.QInputDialog.getDouble(self, "Annotation", "x position:",
                                                       float(np.median(x)), float(np.min(x)), float(np.max(x)), 8)
                if ok2:
                    yvalue = float(np.interp(xvalue, x, y))
                    self.annotations.append((xvalue, yvalue, value.strip()))
                    self.draw()
        elif action == "clear_annotations":
            self.annotations = []
            self.draw()
        elif action == "clear_tangents":
            self.tangents = []
            self.draw()
        if text:
            self.log.setPlainText(self.log.toPlainText() + "\n\n" + text)

    # ---- series ----
    def show_series(self, *_):
        i, cols = self.which.currentIndex(), list(self.df.columns)
        s = self.series[i] if i >= 0 else dict(x=cols[0], y=cols[-1], xe="", ye="", model="", guess="")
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
            text += [f"  {k} = {pm(v, np.sqrt(abs(F['cov'][j, j])))}" for j, (k, v) in
                     enumerate(zip(F["names"], F["p"]))]
            parameter_values = dict(zip(F["names"], F["p"]))
            for item in self.quantities.toPlainText().split(";"):
                item = item.strip()
                if "=" not in item:
                    continue
                name, src = (part.strip() for part in item.split("=", 1))
                try:
                    expr = parse(src)
                    used = [str(s) for s in expr.free_symbols]
                    unknown = [k for k in used if k not in parameter_values]
                    if unknown:
                        raise ValueError("unknown fitted parameter(s): " + ", ".join(unknown))
                    substitutions = {sp.Symbol(k): parameter_values[k] for k in used}
                    value = float(expr.subs(substitutions).evalf())
                    gradient = []
                    for k in used:
                        derivative = sp.diff(expr, sp.Symbol(k)).subs(substitutions)
                        gradient.append(float(derivative.evalf()))
                    cov_indices = [F["names"].index(k) for k in used]
                    variance = 0.0
                    for a, ka in enumerate(cov_indices):
                        for b, kb in enumerate(cov_indices):
                            variance += gradient[a] * F["cov"][ka, kb] * gradient[b]
                    error = np.sqrt(abs(variance))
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
                error = np.sqrt(abs(F["cov"][j, j]))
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
        for c in new.select_dtypes("object").columns:
            new[c] = pd.to_numeric(new[c].astype(str).str.replace(",", ".", regex=False), errors="coerce")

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
                    extrapolate=self.extrapolate.text())

    def apply_session_data(self, d):
        for w, t in zip((self.title, self.xlab, self.ylab), d.get("text", ["", "", ""])):
            w.setText(t)
        self.theory.setPlainText(d.get("theory", ""))
        self.quantities.setPlainText(d.get("quantities", ""))
        self.extrapolate.setText(d.get("extrapolate", ""))
        df = pd.read_json(io.StringIO(d["df"]), orient="split")
        self.restore((df, d["err"], d["calc"], d["series"]))
        self.example = False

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
            pdf.savefig(self.fig); pdf.savefig(self.eq)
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
