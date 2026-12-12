import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from src.engine.applications import cantilever, grid_study

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None


class CatalogTests(unittest.TestCase):
    def test_units_orientation_and_rejections(self):
        best, rows = cantilever.size_catalog()
        self.assertEqual((best.width_mm, best.depth_mm), (10, 20))
        for actual, expected in [(best.mass_kg, .32), (best.stress_mpa, 30),
                                 (best.strain, .00015), (best.deflection_mm, .2)]:
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(rows[1][1], ["Stress exceeds limit"])
        self.assertEqual(rows[2][1], ["Deflection exceeds limit"])
        _, [(rotated, _)] = cantilever.size_catalog([(20, 10)])
        self.assertAlmostEqual(rotated.mass_kg, best.mass_kg)
        self.assertAlmostEqual(rotated.deflection_mm, 4 * best.deflection_mm)
        none, rows = cantilever.size_catalog(deflection_limit=.1)
        self.assertIsNone(none)
        self.assertTrue(all(reasons for _, reasons in rows))

    def test_invalid_input(self):
        for args in [dict(modulus_gpa=0), dict(density_kg_m3=-1), dict(sections=[]),
                     dict(sections=[(float("nan"), 20)]), dict(load_n=-5)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                cantilever.size_catalog(**args)


@unittest.skipUnless(find_spec("jax") and find_spec("scipy"), "optional optimization dependencies")
class ContinuousDesignTests(unittest.TestCase):
    def test_optimizer_and_case_derivatives(self):
        import jax
        import jax.numpy as jnp
        from src.engine.applications import optimize_beam, optimize_splitter
        from src.engine.optimization.gradient_optimizer import optimize

        with jax.enable_x64(True):
            result, _, _ = optimize(optimize_beam.model, [20.], [(5., 40.)])
            self.assertAlmostEqual(result.x[0], 19.37458612, places=7)
            self.assertIs(optimize_splitter.optimize, optimize)
            # Trace the real CFD objective and its derivative without time-stepping a junction.
            derivative = jax.jacfwd(lambda x: optimize_splitter.model(x)[0])
            self.assertEqual(jax.eval_shape(derivative, jnp.array([2.])).shape, (1, 1))


@unittest.skipUnless(AppTest, "install Streamlit to run browser workflow smoke tests")
class BrowserTests(unittest.TestCase):
    def test_pages_and_explicit_runs(self):
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertIn("10 × 20", app.success[0].value)
        app.number_input[-1].set_value(.10).run()
        self.assertIn("No available section", app.warning[0].value)
        with patch.object(grid_study, "run_selection", wraps=grid_study.run_selection) as select:
            app.sidebar.radio[0].set_value("Flow splitter").run()
            select.assert_not_called()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertIn("59.2523%", [m.value for m in app.metric])
            app.number_input(key="split_target").set_value(55.).run()
            self.assertEqual(select.call_count, 1)
            self.assertIn("59.2523%", [m.value for m in app.metric])
            app.number_input(key="split_target").set_value(50.)
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertIn("No verified", app.warning[0].value)
            self.assertIn("unverified", set(app.dataframe[0].value["Check"]))
        app.sidebar.radio[0].set_value("90° bend").run()
        self.assertFalse(app.metric)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertIn("0.48404%", [m.value for m in app.metric])
