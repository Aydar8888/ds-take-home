SCORES = {"Goods": 0.944, "Transport": 0.925, "Realty": 0.896, "Services": 0.781}


def upper(n, p, added, removed, swapped, f):
    if added + removed + swapped == 0:
        return 0.0


    best = -1.0
    for tp in range(p + 1):
        for t in range(tp, n + 1):
            if not p + t:
                continue
            old = 2 * tp / (p + t)
            if abs(old - f) > 0.000500001:
                continue
            newp = p + added - removed
            newtp = min(t, newp, tp + added + swapped)
            best = max(best, 2 * newtp / max(1, t + newp) - old)
    return best
