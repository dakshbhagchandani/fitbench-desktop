import os
import tempfile
import unittest
import io
import pandas as pd

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import fitbench


class FitTests(unittest.TestCase):
    def test_line_fit(self):
        x = np.arange(1.0, 7.0)
        y = 2.0 * x + 1.0
        result = fitbench.fit(fitbench.MODELS["Line"], x, y, None, None)
        parameters = dict(zip(result["names"], result["p"]))
        self.assertAlmostEqual(parameters["m"], 2.0, places=5)
        self.assertAlmostEqual(parameters["c"], 1.0, places=5)

    def test_weighted_fit_reports_chi_squared(self):
        x = np.arange(1.0, 6.0)
        y = 3.0 * x + 2.0
        errors = np.full_like(x, 0.1)
        result = fitbench.fit(fitbench.MODELS["Line"], x, y, None, errors)
        self.assertTrue(result["weighted"])
        self.assertGreaterEqual(result["dof"], 1)

    def test_semicolon_decimal_csv(self):
        frame = fitbench.parse_csv_text("Time;Length;Length_error\n1;2,50;0,01\n2;3,50;0,02\n")
        self.assertEqual(list(frame.columns), ["Time", "Length", "Length_error"])
        self.assertAlmostEqual(frame["Length"].iloc[0], 2.5)

    def test_pipe_csv_and_duplicate_headers(self):
        frame = fitbench.parse_csv_text("x|y|y\n1|2|3\n2|4|6\n")
        self.assertEqual(frame.columns.tolist(), ["x", "y", "y_1"])

    def test_clock_and_date_conversion(self):
        frame = pd.DataFrame({"clock": ["1:30", "2:00"], "date": ["2026-01-01", "2026-01-03"]})
        converted = fitbench.convert_dates(frame)
        self.assertIn("clock", converted)
        self.assertIn("date", converted)
        self.assertAlmostEqual(frame["clock"].iloc[0], 5400)
        self.assertEqual(frame["date"].iloc[1], 2)

    def test_large_csv_stays_bounded_for_table(self):
        rows = "\n".join(f"{i},{i*i}" for i in range(50000))
        frame = fitbench.parse_csv_text("x,y\n" + rows)
        self.assertEqual(len(frame), 50000)


class GuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qt_app = fitbench.W.QApplication.instance() or fitbench.W.QApplication([])

    def test_window_creates_and_save_extensions_are_added(self):
        window = fitbench.App()
        self.assertEqual(window.windowTitle(), "Fitbench")
        self.assertEqual(window.save_path("/tmp/fitbench", ".csv"), "/tmp/fitbench.csv")
        self.assertEqual(window.save_path("/tmp/fitbench.CSV", ".csv"), "/tmp/fitbench.CSV")
        window.close()
        self.qt_app.processEvents()

    def test_theory_quantity_and_autosave_fields_round_trip(self):
        window = fitbench.App()
        window.theory.setPlainText("Ideal : 2*x + 1")
        window.quantities.setPlainText("g = 4*pi^2/m")
        window.extrapolate.setText("12")
        data = window.session_data()
        self.assertEqual(data["theory"], "Ideal : 2*x + 1")
        self.assertEqual(data["quantities"], "g = 4*pi^2/m")
        self.assertEqual(data["extrapolate"], "12")
        window.close()
        self.qt_app.processEvents()


if __name__ == "__main__":
    unittest.main()
