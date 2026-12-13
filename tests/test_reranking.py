"""Проверка двух способов заменить выбранную цену."""

import unittest

from price.rerank import decide


class RerankTests(unittest.TestCase):
    """Проверить решения при расхождении моделей."""

    def test_ensemble(self) -> None:
        """Ансамбль подтвердил замену, одиночная модель сохранила старую цену."""
        self.assertEqual(decide("15", "15000", 0.8633, "15", "15000", []), "15000")

    def test_single_model(self) -> None:
        """Без поддержки ансамбля требуется согласие одиночной модели."""
        self.assertEqual(decide("1 млн", "1050", 0.8162, "1050", "1 млн", []), "1050")
        self.assertEqual(decide("1 млн", "1050", 0.8162, "1 млн", "1 млн", []), "1 млн")

    def test_threshold(self) -> None:
        """Проверить нижнюю границу оценки для одиночной модели."""
        self.assertEqual(decide("15", "15000", 0.70, "15000", "15", []), "15000")
        self.assertEqual(decide("15", "15000", 0.69, "15000", "15", []), "15")
