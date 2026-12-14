import unittest

import numpy as np

from src.muestreo import muestra_estratificada


class MuestreoTests(unittest.TestCase):
    def setUp(self):
        self.imagenes = {
            2020: np.column_stack((np.zeros(20, dtype=np.uint8), np.arange(20, dtype=np.uint8))),
            2021: np.column_stack((np.ones(20, dtype=np.uint8), np.arange(20, dtype=np.uint8))),
        }

    def test_sample_represents_each_year_and_is_reproducible(self):
        first = muestra_estratificada(self.imagenes, (2020, 2021), 10, 7)
        second = muestra_estratificada(self.imagenes, (2020, 2021), 10, 7)

        self.assertEqual(len(first), 10)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(np.count_nonzero(first[:, 0] == 0), 5)
        self.assertEqual(np.count_nonzero(first[:, 0] == 1), 5)

    def test_full_size_returns_all_years(self):
        sample = muestra_estratificada(self.imagenes, (2020, 2021), 40, 4)

        self.assertEqual(len(sample), 40)
        self.assertTrue(sample.flags.c_contiguous)
        self.assertEqual(np.count_nonzero(sample[:, 0] == 0), 20)
        self.assertEqual(np.count_nonzero(sample[:, 0] == 1), 20)

    def test_rejects_sizes_outside_available_population(self):
        with self.assertRaises(ValueError):
            muestra_estratificada(self.imagenes, (2020, 2021), 41, 4)


if __name__ == "__main__":
    unittest.main()
