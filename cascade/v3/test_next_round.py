from next_round import supported


def test_unit_rate():
    rate = {"side": False, "text": "300₽/кг"}
    assert not supported([rate], "300₽")
    assert supported([{"side": True, "text": "Какой бюджет?"}, rate], "300₽")
    assert not supported([{"side": False, "text": "Какой бюджет?"}, rate], "300₽")
    assert not supported([{"side": False, "text": "Если сдавать 670 р за кг."}], "670 р")
    assert supported([{"side": False, "text": "Готов платить 250 за час"}], "250")


def test_role():
    assert not supported([{"side": True, "text": "500"}], "500")
    assert supported([{"side": False, "text": "500"}], "500")
