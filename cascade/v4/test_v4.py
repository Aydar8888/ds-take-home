from types import SimpleNamespace

import numpy as np
from fit import OUT, collect, nearest


def test_knn_uses_distinct_messages_and_same_vertical():
    d = SimpleNamespace(
        msg=[(0, 0), (0, 0), (1, 0), (2, 0), (3, 0)],
        y=np.array([0, 1, 0, 1, 0]),
        x=np.zeros((5, 24)),
        cat=np.array(["Goods", "Goods", "Realty", "Goods"]),
        owners=np.array([0, 0, 1, 2, 3]),
    )
    v = np.ones((5, 1))
    result = nearest(d, np.arange(4), np.array([4]), v, np.arange(5))
    assert np.isclose(result[0, 2], 0.5)
    assert np.isclose(result[0, 3], 0.5)


def test_groups_and_caches():
    d = collect()
    for cut, stop, folder in zip(d.split[:2], d.split[1:], ("dev", "final"), strict=True):
        valid = np.arange(cut)
        valid = valid[~np.isin(d.group[valid], d.group[cut:stop])]
        seen = set()
        covered = []
        for i in range(5):
            with (
                np.load(OUT / folder / f"fold{i}.npz") as f,
                np.load(OUT / folder / f"knn{i}.npz") as kn,
            ):
                assert str(f["sig"]) == str(kn["sig"]) == d.sig
                ix = f["hold"]
                assert np.array_equal(ix, kn["hold"])
                assert np.array_equal(
                    f["ext"], np.flatnonzero((d.owners >= cut) & (d.owners < stop))
                )
                assert np.isfinite(f["scores"]).all() and np.isfinite(kn["scores"]).all()
                groups = set(d.group[d.owners[ix]])
                assert not groups.intersection(seen)
                seen.update(groups)
                covered.extend(ix)
        assert np.array_equal(np.sort(covered), np.flatnonzero(np.isin(d.owners, valid)))
