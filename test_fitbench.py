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

    def test_weighted_line_matches_closed_form_wls_and_covariance(self):
        x = np.array([0.0, 1.0, 2.0, 4.0, 5.0])
        y = np.array([1.2, 2.7, 5.1, 8.6, 11.4])
        errors = np.array([0.2, 0.5, 0.3, 0.8, 0.4])
        design = np.column_stack((np.ones_like(x), x))
        weights = 1 / errors**2
        expected_cov = np.linalg.inv(design.T @ (weights[:, None] * design))
        expected_params = expected_cov @ design.T @ (weights * y)

        result = fitbench.fit(fitbench.MODELS["Line"], x, y, None, errors)

        np.testing.assert_allclose(result["p"], expected_params, rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(result["cov"], expected_cov, rtol=1e-7, atol=1e-9)
        self.assertAlmostEqual(result["chi"], np.sum(((y - design @ expected_params) / errors) ** 2), places=8)

    def test_unweighted_line_covariance_matches_residual_scaled_ols(self):
        x = np.array([0.0, 1.0, 2.0, 4.0, 5.0])
        y = np.array([1.2, 2.7, 5.1, 8.6, 11.4])
        design = np.column_stack((np.ones_like(x), x))
        expected_params = np.linalg.lstsq(design, y, rcond=None)[0]
        residuals = y - design @ expected_params
        expected_cov = (residuals @ residuals / (len(x) - 2)) * np.linalg.inv(design.T @ design)

        result = fitbench.fit(fitbench.MODELS["Line"], x, y, None, None)

        np.testing.assert_allclose(result["p"], expected_params, rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(result["cov"], expected_cov, rtol=1e-7, atol=1e-9)

    def test_linear_prediction_band_matches_analytic_covariance(self):
        x = np.array([0.0, 1.0, 2.0, 4.0, 5.0])
        y = np.array([1.2, 2.7, 5.1, 8.6, 11.4])
        errors = np.array([0.2, 0.5, 0.3, 0.8, 0.4])
        result = fitbench.fit(fitbench.MODELS["Line"], x, y, None, errors)
        xs = np.array([0.5, 2.5, 4.5])
        gradient = np.column_stack((np.ones_like(xs), xs))
        expected = np.sqrt(np.einsum("ij,jk,ik->i", gradient, result["cov"], gradient))

        np.testing.assert_allclose(fitbench.band(result, xs), expected, rtol=1e-5, atol=1e-8)

    def test_derived_quantity_uses_off_diagonal_covariance(self):
        names = ["c", "m"]
        params = np.array([3.0, 2.0])
        covariance = np.array([[4.0, 1.0], [1.0, 9.0]])

        value, error, _ = fitbench.quantity_with_uncertainty("2*c + m", names, params, covariance)

        self.assertEqual(value, 8.0)
        self.assertAlmostEqual(error, np.sqrt(29.0))
        with self.assertRaisesRegex(ValueError, "unknown fitted parameter"):
            fitbench.quantity_with_uncertainty("m + missing", names, params, covariance)

    def test_negative_fit_error_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "must not be negative"):
            fitbench.fit(fitbench.MODELS["Line"], [1, 2, 3], [3, 5, 7], None, [0.1, -0.2, 0.1])

    def test_semicolon_decimal_csv(self):
        frame = fitbench.parse_csv_text("Time;Length;Length_error\n1;2,50;0,01\n2;3,50;0,02\n")
        self.assertEqual(list(frame.columns), ["Time", "Length", "Length_error"])
        self.assertAlmostEqual(frame["Length"].iloc[0], 2.5)

    def test_pipe_csv_and_duplicate_headers(self):
        frame = fitbench.parse_csv_text("x|y|y\n1|2|3\n2|4|6\n")
        self.assertEqual(frame.columns.tolist(), ["x", "y", "y_1"])

    def test_mixed_csv_preserves_categories_and_numeric_columns(self):
        frame = fitbench.parse_csv_text(
            "species,sepal_length,petal_length\nsetosa,5.1,1.4\nversicolor,7.0,4.7\n"
        )
        self.assertEqual(frame["species"].tolist(), ["setosa", "versicolor"])
        self.assertEqual(frame["sepal_length"].tolist(), [5.1, 7.0])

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

    def test_interpolation_averages_repeated_x_values(self):
        result = fitbench.analyze("Interpolate", [1, 1, 2], [2, 4, 8], 1)
        self.assertIn("3", result["text"])
        self.assertIn("Repeated X values averaged", result["text"])
        tangent = fitbench.analyze("Tangent", [0, 1, 1, 2, 3], [1, 3, 5, 5, 7], 1)
        self.assertIn("Repeated X values averaged", tangent["text"])
        self.assertTrue(np.all(np.isfinite(tangent["plot"][2])))

    def test_fft_requires_uniform_sampling_and_histogram_returns_plot(self):
        x = np.arange(8.0)
        y = np.sin(2 * np.pi * x / 4)
        result = fitbench.analyze("FFT", x, y)
        self.assertEqual(result["plot"][0], "fft")
        trend = np.arange(144.0) * 0.3 + 5 * np.sin(2 * np.pi * np.arange(144.0) / 12)
        detrended = fitbench.analyze("FFT", np.arange(144.0), trend, detrend=True)
        freqs, amplitudes = detrended["plot"][1:3]
        peak = freqs[np.argmax(amplitudes[1:]) + 1]
        self.assertAlmostEqual(peak, 1 / 12, places=8)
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
        cls.test_home = tempfile.TemporaryDirectory()
        cls.old_home = os.environ.get("HOME")
        cls.old_xdg_config_home = os.environ.get("XDG_CONFIG_HOME")
        os.environ["HOME"] = cls.test_home.name
        os.environ["XDG_CONFIG_HOME"] = os.path.join(cls.test_home.name, ".config")
        cls.qt_app = fitbench.W.QApplication.instance() or fitbench.W.QApplication([])

    @classmethod
    def tearDownClass(cls):
        cls.qt_app.processEvents()
        if cls.old_home is None:
            os.environ.pop("HOME", None)
        else:
            os.environ["HOME"] = cls.old_home
        if cls.old_xdg_config_home is None:
            os.environ.pop("XDG_CONFIG_HOME", None)
        else:
            os.environ["XDG_CONFIG_HOME"] = cls.old_xdg_config_home
        cls.test_home.cleanup()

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
        self.assertEqual(names[0], "Data")
        self.assertEqual(names[1], "Graph")
        self.assertIn("Analysis", names)
        self.assertEqual(window.data_summary.text(), "6 rows · 6 columns · 6 numeric")
        self.assertTrue(window.open_csv_button.isEnabled())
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

    def test_results_show_covariance_propagated_derived_quantity(self):
        window = fitbench.App()
        window.quantities.setPlainText("q = 2*c + m")
        window.results = [{
            "y": "Y", "x": "X", "rows": np.arange(3),
            "fit": {
                "expr": fitbench.parse("m*x+c"), "names": ["c", "m"],
                "p": np.array([3.0, 2.0]), "cov": np.array([[4.0, 1.0], [1.0, 9.0]]),
                "weighted": False,
            },
        }]

        window.write_results()

        self.assertIn(f"q = {fitbench.pm(8.0, np.sqrt(29.0))}", window.log.toPlainText())
        window.close()
        self.qt_app.processEvents()

    def test_collaboration_tab_and_comments_round_trip_with_sessions(self):
        window = fitbench.App()
        names = [window.tabs.tabText(i) for i in range(window.tabs.count())]
        self.assertIn("Collaboration", names)
        comment = {
            "id": "comment-1", "name": "Partner", "time": "2026-12-13T10:00",
            "text": "Check the outlier in row 3.",
        }
        window._add_collaboration_comment(comment)

        saved = window.session_data()
        self.assertEqual(saved["comments"], [comment])
        self.assertIn("Partner", window.collab_comment_list.item(0).text())
        window.collab_comments.clear()
        window.apply_session_data(saved, announce=False)
        self.assertEqual(window.collab_comments, [comment])
        window.close()
        self.qt_app.processEvents()

    def test_host_accepts_current_revision_and_rejects_stale_shared_edits(self):
        class FakeRelay:
            def __init__(self):
                self.messages = []

            def send(self, message):
                self.messages.append(message)

        window = fitbench.App()
        relay = FakeRelay()
        window.collab_client = relay
        window.collab_is_host = True
        window.collab_id = "host-id"
        changed = window.session_data()
        frame = pd.read_json(io.StringIO(changed["df"]), orient="split")
        frame.loc[0, "L"] = 9.0
        changed["df"] = frame.to_json(orient="split")

        window.handle_collaboration_message({
            "type": "proposal", "origin": "guest-id", "base_revision": 0, "data": changed,
        })

        self.assertEqual(window.df.loc[0, "L"], 9.0)
        self.assertEqual(window.collab_revision, 1)
        self.assertEqual(relay.messages[-1]["type"], "state")
        self.assertEqual(relay.messages[-1]["origin"], "guest-id")

        window.handle_collaboration_message({
            "type": "proposal", "origin": "guest-id", "base_revision": 0, "data": changed,
        })
        self.assertTrue(relay.messages[-1]["conflict"])
        self.assertEqual(relay.messages[-1]["target"], "guest-id")
        window.collab_client = None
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

    def test_csv_import_keeps_categorical_columns(self):
        window = fitbench.App()
        window.example = True
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "mixed.csv")
            with open(path, "w", encoding="utf-8") as file:
                file.write("group,x,y\nA,1,2.1\nB,2,4.0\n")
            window.load_csv(path)
            self.assertEqual(window.df["group"].tolist(), ["A", "B"])
            self.assertEqual(window.df["x"].tolist(), [1.0, 2.0])
        window.close()
        self.qt_app.processEvents()


if __name__ == "__main__":
    unittest.main()
