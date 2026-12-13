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

    def test_analysis_statistics_integral_interpolation_and_tangent(self):
        x = np.arange(6.0)
        y = 2 * x + 1
        self.assertIn("Mean:", fitbench.analyze("Statistics", x, y)["text"])
        self.assertAlmostEqual(float(fitbench.analyze("Integral", x, y)["text"].split(": ")[1]), 30.0)
        self.assertIn("Interpolated Y", fitbench.analyze("Interpolate", x, y, 2.5)["text"])
        tangent = fitbench.analyze("Tangent", x, y, 2.5)
        self.assertAlmostEqual(tangent["plot"][2][1] - tangent["plot"][2][0], 10.0)

    def test_fft_requires_uniform_sampling_and_histogram_returns_plot(self):
        x = np.arange(8.0)
        y = np.sin(2 * np.pi * x / 4)
        result = fitbench.analyze("FFT", x, y)
        self.assertEqual(result["plot"][0], "fft")
        with self.assertRaisesRegex(ValueError, "evenly spaced"):
            fitbench.analyze("FFT", [0, 1, 2.3, 3], [1, 2, 1, 2])
        self.assertEqual(fitbench.analyze("Histogram", x, y)["plot"][0], "histogram")

    def test_column_operations_respect_input_length_and_require_valid_coordinates(self):
        x = np.arange(4.0)
        y = x ** 2
        name, result = fitbench.column_operation_values("derivative", x, y)
        self.assertEqual(name, "derivative")
        self.assertEqual(len(result), len(y))
        with self.assertRaisesRegex(ValueError, "window"):
            fitbench.column_operation_values("smooth", x, y, 8)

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

    def test_analysis_tab_has_discoverable_controls(self):
        window = fitbench.App()
        names = [window.tabs.tabText(i) for i in range(window.tabs.count())]
        self.assertIn("Analysis", names)
        self.assertEqual(window.analysis_action.count(), 6)
        self.assertTrue(window.analysis_run.isEnabled())
        self.assertEqual(window.operation_y.currentText(), "T_sq")
        self.assertEqual(window.operation_x.currentText(), "L")
        self.assertIn("T_sq vs L", window.analysis_series_label.text())
        window.analysis_action.setCurrentText("Statistics")
        window.run_selected_analysis()
        self.assertIn("Mean:", window.analysis_output.toPlainText())

        window.operation_y.setCurrentText("T_sq")
        window.operation_x.setCurrentText("L")
        window.run_selected_column_operation()
        self.assertIn("T_sq_derivative", window.df.columns)
        window.close()
        self.qt_app.processEvents()

    def test_analysis_can_be_run_and_exported_in_report(self):
        window = fitbench.App()
        window.analysis_action.setCurrentText("Statistics")
        window.run_selected_analysis()
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "report.pdf")
            window.report(path)
            self.assertTrue(os.path.isfile(path))
            self.assertGreater(os.path.getsize(path), 1000)
        window.close()
        self.qt_app.processEvents()


if __name__ == "__main__":
    unittest.main()
