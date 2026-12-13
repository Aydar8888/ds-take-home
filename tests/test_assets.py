"""Проверка состава числовых файлов для повторного запуска."""

import unittest

from price.schema import load_scores


def numeric(value: object) -> bool:
    """Разрешить только числа, списки чисел и пустой ответ."""
    if isinstance(value, list):
        return all(numeric(item) for item in value)
    return value is None or type(value) in (int, float)


class AssetTests(unittest.TestCase):
    """Проверить отсутствие текста и форму выходов моделей."""

    def test_files(self) -> None:
        """Проверить обе выборки без доступа к исходным CSV."""
        for split, size in (("val", 3621), ("test", 3349)):
            scores = load_scores(split)
            self.assertEqual(len(scores), size)
            for row in scores:
                self.assertTrue(all(numeric(value) for value in row.values()))
                self.assertEqual(len(row["models"]), 4)
                self.assertEqual(len(row["folds"]), 5)
                self.assertEqual([len(group) for group in row["neighbors"]], [5] * 4)
