import unittest

import numpy as np

from src.modelo_reparto import (
    ModeloTiempo,
    ajustar_interferencia,
    ajustar_modelo,
    alfa_optimo,
    grilla_alfa,
    planificar,
    planificar_piloto,
    ruido_relativo,
)


class ModeloRepartoTests(unittest.TestCase):
    def test_ajusta_modelo_de_costo_con_datos_sinteticos(self):
        expected = ModeloTiempo(0.002, 2e-9, 0.3e-9)
        points = []
        for n in (1e6, 4e6, 12e6, 30e6):
            for k in (3, 8, 16):
                points.append((n, k, expected.predecir(n, k)))

        fitted = ajustar_modelo(points)

        self.assertAlmostEqual(fitted.h, expected.h, places=8)
        self.assertAlmostEqual(fitted.a, expected.a, places=14)
        self.assertAlmostEqual(fitted.b, expected.b, places=14)

    def test_alpha_grid_covers_cpu_gpu_and_intermediate_splits(self):
        values = grilla_alfa(40)

        self.assertEqual(values[0], 0.0)
        self.assertEqual(values[-1], 1.0)
        self.assertTrue(np.any((values > 0) & (values < 1)))

    def test_alpha_optimum_can_be_cpu_dominant(self):
        cpu = ModeloTiempo(0.01, 1e-9, 0.1e-9)
        gpu = ModeloTiempo(0.03, 8e-9, 0.5e-9)

        self.assertLess(alfa_optimo(cpu, gpu, 1e6, 5, 0.0), 0.5)

    def test_selector_avoids_hybrid_when_gain_is_inside_noise_margin(self):
        cpu = ModeloTiempo(0.01, 2e-9, 0.2e-9)
        gpu = ModeloTiempo(0.005, 1e-9, 0.1e-9)

        plan = planificar(cpu, gpu, 10e6, 5, 0.0, ruido=0.1)

        self.assertEqual(plan.modo, "gpu")
        self.assertGreaterEqual(plan.margen_ruido, 0.0)

    def test_selector_uses_hybrid_when_predicted_gain_is_clear(self):
        cpu = ModeloTiempo(0.001, 8e-9, 0.5e-9)
        gpu = ModeloTiempo(0.005, 12e-9, 0.8e-9)

        plan = planificar(cpu, gpu, 20e6, 5, 0.0, ruido=0.001)

        self.assertEqual(plan.modo, "hibrido")
        self.assertGreater(plan.tiempo_mejor_puro, plan.tiempo_estimado)

    def test_selector_abstains_from_hybrid_outside_calibrated_sizes(self):
        cpu = ModeloTiempo(0.001, 8e-9, 0.5e-9)
        gpu = ModeloTiempo(0.005, 12e-9, 0.8e-9)

        plan = planificar(
            cpu,
            gpu,
            20e6,
            5,
            0.0,
            ruido=0.001,
            rango_n_calibrado=(1e6, 10e6),
        )

        self.assertEqual(plan.modo, "cpu")
        self.assertEqual(plan.alfa, 0.0)
        self.assertIn("fuera del rango", plan.motivo)

    def test_relative_noise_uses_median_absolute_deviation(self):
        self.assertGreater(ruido_relativo([[1.0, 1.1, 0.9, 1.0]]), 0)
        self.assertEqual(ruido_relativo([[1.0, 1.0, 1.0]]), 0)

    def test_interference_model_uses_alpha_size_and_class_count(self):
        scale = 10e6
        expected = (0.0001, 0.0002, 0.00001)
        points = []
        for n in (1e6, 5e6, 10e6):
            for k in (3, 8, 16):
                for alpha in (0.25, 0.5, 0.75, 0.9):
                    q = alpha * (1 - alpha)
                    penalty = q * (
                        expected[0] + expected[1] * n / scale + expected[2] * k
                    )
                    points.append((n, k, alpha, penalty))

        model = ajustar_interferencia(points, scale)

        self.assertAlmostEqual(model.c0, expected[0], places=10)
        self.assertAlmostEqual(model.c_n, expected[1], places=10)
        self.assertAlmostEqual(model.c_k, expected[2], places=10)
        self.assertEqual(model.predecir(5e6, 8, 1.0), 0.0)

    def test_pilot_selects_best_measured_hybrid_split(self):
        measurements = {
            0.0: [10.0, 10.1, 9.9],
            0.5: [6.0, 6.1, 5.9],
            0.75: [4.0, 4.1, 3.9],
            0.9: [4.8, 4.9, 4.7],
            1.0: [5.0, 5.1, 4.9],
        }

        plan = planificar_piloto(measurements)

        self.assertEqual(plan.modo, "hibrido")
        self.assertEqual(plan.alfa, 0.75)

    def test_pilot_falls_back_to_pure_mode_when_gain_is_uncertain(self):
        measurements = {
            0.0: [10.0, 10.5, 9.5],
            0.75: [4.7, 5.0, 4.8],
            1.0: [5.0, 5.5, 4.5],
        }

        plan = planificar_piloto(measurements, factor_seguridad=10.0)

        self.assertEqual(plan.modo, "gpu")
        self.assertEqual(plan.alfa, 1.0)

    def test_pilot_uses_calibration_noise_for_single_measurements(self):
        measurements = {
            0.0: [10.0],
            0.5: [4.0],
            1.0: [5.0],
        }

        plan = planificar_piloto(measurements, ruido_previo=0.15)

        self.assertEqual(plan.modo, "gpu")
        self.assertEqual(plan.alfa, 1.0)


if __name__ == "__main__":
    unittest.main()
