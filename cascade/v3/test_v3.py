import numpy as np
import pytest
from combine import scores, structured
from common import save
from data import NONE, Chat
from prepare import candidates


def make_row(text):
    messages = [{"side": True, "text": "Продавец 999 рублей"}, {"side": False, "text": text}]
    opts, n = candidates(Chat("001", "Realty", messages, NONE))
    assert all(i == 1 for i, *_ in opts)
    return dict(messages=messages, old=n, spans=[(i, a, b) for i, a, b, *_ in opts])


def test_contiguous():
    r = make_row("Готов дать миллион 100")
    assert structured(r, NONE, 0.95) == "миллион 100"
    assert structured(r, NONE, 0.1) == NONE


def test_ambiguous():
    r = make_row("миллион 100 или миллион 200")
    assert structured(r, NONE, 0.95) == NONE
    assert structured(make_row("от 100-200"), NONE, 0.99) == NONE


def test_suffix():
    assert structured(make_row("Могу 50 в месяц"), "50", 0.9) == "50 в месяц"


def test_signature(tmp_path):
    p = tmp_path / "x.npz"
    save(p, "a", np.zeros(3), np.zeros(4))
    scores(p, "a", "test", 4)
    with pytest.raises(ValueError):
        scores(p, "b", "test", 4)
    with pytest.raises(ValueError):
        scores(p, "a", "val", 4)


def test_agreement():
    from combine import consensus

    row = make_row("100 или 200")
    n = len(row["spans"])
    u = np.full(n, -2.0)
    v = u.copy()
    u[0] = 3
    v[-1] = 3
    assert consensus([row], [u, v], [NONE], [0.95]) == [NONE]
    assert consensus([row], [u, u], [NONE], [0.95]) == ["100"]
    assert consensus([row], [u, u], [NONE], [0.05]) == [NONE]
