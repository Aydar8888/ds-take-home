"""Проверки выбора между ценами."""
import unittest
from price.rerank import decide


class RerankTests(unittest.TestCase):
    """Проверить согласование ранжировщиков."""

    def test_ensemble(self) -> None:
        """Ансамбль поддержал замену."""
        self.assertEqual(decide("15", "15000", 0.8633, "15", "15000", []), "15000")

    def test_single(self) -> None:
        """Одиночная модель подтвердила замену."""
        self.assertEqual(decide("1 млн", "1050", 0.8162, "1050", "1 млн", []), "1050")

    def test_threshold(self) -> None:
        """Низкая оценка блокирует замену."""
        self.assertEqual(decide("15", "15000", 0.69, "15000", "15", []), "15")
