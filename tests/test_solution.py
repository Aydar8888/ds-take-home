"""Проверки на искусственных диалогах без исходных переписок."""

import unittest

from price.evaluation import error_kind, evaluate
from price.final import finish
from price.ranking import amount, select
from price.schema import Message, fragment


def buyer(text: str) -> Message:
    """Составить тестовую реплику покупателя."""
    return Message(side=False, text=text)


def seller(text: str) -> Message:
    """Составить тестовую реплику продавца."""
    return Message(side=True, text=text)


class ExtractionTests(unittest.TestCase):
    """Проверить выбор строки и ограничения по роли."""

    def test_format(self) -> None:
        """Пробелы и исходное написание должны сохраниться."""
        self.assertEqual(fragment([buyer("За 5 000 ₽?")], [0, 3, 10]), "5 000 ₽")

    def test_seller(self) -> None:
        """Сумма продавца не может быть источником ответа."""
        with self.assertRaises(ValueError):
            fragment([seller("500")], [0, 0, 3])

    def test_raise(self) -> None:
        """После отказа допустимо короткое встречное предложение."""
        messages = [buyer("За 700?"), seller("Мало"), buyer("800?")]
        self.assertEqual(select(messages, "700", {"800", "700"}), "800")

    def test_condition(self) -> None:
        """Сумма для другого состояния товара не заменяет фактическую."""
        messages = [
            buyer("90000 дорого"), seller("Сколько дадите?"), buyer("80000 готов дать"),
            buyer("Была бы не битая 90000 забрал бы"),
        ]
        self.assertEqual(finish(messages, "Transport", "90000"), "80000")

    def test_repeated(self) -> None:
        """Первый отказ не отменяет следующего согласия."""
        messages = [buyer("За 300 не дам"), buyer("Ладно, за 300 заберу")]
        self.assertEqual(finish(messages, "Goods", "300"), "300")

    def test_verbal(self) -> None:
        """Разговорную сумму можно извлечь дословно."""
        self.assertEqual(finish([buyer("За сотку заберу")], "Goods", "NONE"), "сотку")

    def test_conversion(self) -> None:
        """Сравнить разные способы записи суммы."""
        self.assertEqual(amount("1,5 млн"), amount("1 500 000"))

    def test_metric(self) -> None:
        """Неправильная сумма увеличивает оба счётчика ошибок."""
        self.assertEqual(error_kind("20 к", "20"), "другая строка")
        rows = [{"vertical": "Goods", "target": value} for value in ("5", "10", "NONE")]
        self.assertEqual(evaluate(rows, ["5", "9", "NONE"])["Goods"], 0.5)
