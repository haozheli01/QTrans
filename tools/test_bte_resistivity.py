"""Checks for metallic resistivity and its conductivity input."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from qtrans.calculator import QTransCalculator
from qtrans.calculator.registry import resolve_calculation
from qtrans.calculator.workflows.resistivity import resistivity_tensor
from qtrans.config import apply_defaults
from qtrans.core.defaults import calculator_default_parameters


class ResistivityTest(unittest.TestCase):
    def test_bulk_tensor_and_units(self):
        sigma = 1.e7 * np.array([[4., 1., 0.], [1., 2., 0.], [0., 0., 5.]])
        rho = resistivity_tensor(sigma)
        expected = [[20/7, -10/7, 0.], [-10/7, 40/7, 0.], [0., 0., 2.]]
        np.testing.assert_allclose(rho, expected)

    def test_parallel_channels_and_sheet(self):
        # Each spin tensor is singular, while their in-plane sum has full rank.
        sigma = np.array([np.diag([0.01, 0., 0.]), np.diag([0., 0.02, 0.])])
        np.testing.assert_allclose(resistivity_tensor(sigma, True), np.diag([100., 50.]))
        with self.assertRaisesRegex(ValueError, "Singular"):
            resistivity_tensor(sigma)

    def test_collinear_bulk(self):
        sigma = np.array([np.diag([1., 2., 3.]), np.diag([4., 3., 2.])]) * 1.e6
        np.testing.assert_allclose(resistivity_tensor(sigma), np.eye(3) * 20.)

    def test_invalid_conductivity(self):
        for bad in (np.eye(2), np.zeros((3, 3)), np.diag([1., np.nan, 1.]),
                    np.diag([np.inf, 1., 1.])):
            with self.assertRaises(ValueError):
                resistivity_tensor(bad)

    def test_default_workflow_and_rank_zero_output(self):
        calc = QTransCalculator.__new__(QTransCalculator)
        apply_defaults(calc, calculator_default_parameters)
        calc.rank, calc.outdir = 1, 'out'
        calc.spinor_mode = "none"
        calc.cal_mode = 'resistivity'
        calc._initial_conductivity()
        self.assertEqual(calc.mob_level, 'erta')
        calc.conductivity_cal = Mock(return_value=1.e7 * np.eye(3))
        action = resolve_calculation(calc, calc.cal_mode)
        with patch('numpy.savetxt') as save, patch('builtins.print'):
            action()
            save.assert_not_called()
            calc.rank = 0
            rho = action()
            save.assert_called_once()
            self.assertEqual(save.call_args.args[0].name, 'resistivity.dat')
            np.testing.assert_allclose(rho, np.eye(3) * 10.)
            np.testing.assert_array_equal(save.call_args.args[1], rho)
            self.assertIn('micro-Ohm cm', save.call_args.kwargs['header'])
        self.assertEqual(calc.conductivity_cal.call_count, 2)
