"""学習・検証用のレース単位の表（1〜3着、払戻、馬番の並び）を作る。"""
import numpy as np
import pandas as pd
import model as M
from parse import load
from features import to_padded

KIND_LIST = ["win", "place", "umaren", "wide", "trio", "tierce"]
_IDX = {k: {tuple(c): i for i, c in enumerate(M.COMBOS[k].tolist())} for k in ("umaren", "wide", "umatan", "trio", "tierce")}


def race_table(D):
    """D（features.build の出力）→ dict(T=レース表, mask, place, num, top3, ridx, slot, valid)"""
    cols = ["place", "num"]
    X, mask, ridx, slot = to_padded(D, cols)
    place = np.nan_to_num(X[:, :, 0], nan=0).astype(int)
    num = np.nan_to_num(X[:, :, 1], nan=0).astype(int)
    T = D.groupby("race_id", sort=False).agg(date=("date", "first"), venue=("venue", "first"), rno=("rno", "first"), n=("num", "size"),
                                             has=("has_result", "all")).reset_index()
    top3 = M.top3_index(place, mask)
    T["valid"] = T["has"].values & (top3.min(1) >= 0) & (T["n"].values >= 5) & (T["n"].values <= M.MAXN)
    return dict(T=T, mask=mask, place=place, num=num, top3=top3, ridx=ridx, slot=slot)


def payout_index(T, num, kinds=KIND_LIST):
    """払戻表 → {kind: [レースごとの [(組index, 払戻円), ...]]}。組index は model.COMBOS の並び（枠=馬番順の位置）。"""
    P = load("payouts")
    P = P[P.race_id.isin(set(T.race_id)) & P.kind.isin(kinds)]
    pos = {r: i for i, r in enumerate(T.race_id.values)}
    slot_of = [{int(n): s for s, n in enumerate(row) if n > 0} for row in num]
    out = {k: [[] for _ in range(len(T))] for k in kinds}
    for rid, kind, combo, yen in zip(P.race_id.values, P.kind.values, P.combo.values, P.yen.values):
        i = pos[rid]
        try:
            s = [slot_of[i][int(x)] for x in str(combo).split("-")]
        except (KeyError, ValueError):
            continue     # 取消馬など、表にいない馬番
        if kind in ("win", "place"):
            j = s[0]
        elif kind in ("umaren", "wide", "trio"):
            j = _IDX[kind].get(tuple(sorted(s)))
        else:
            j = _IDX[kind].get(tuple(s))
        if j is not None:
            out[kind][i].append((j, int(yen)))
    return out


def hit_matrix(pay, kind, n_combos):
    """[(組, 円)] のリスト → 疎な (rows, cols, yen) 配列"""
    rows, cols, yen = [], [], []
    for i, lst in enumerate(pay[kind]):
        for j, y in lst:
            rows.append(i); cols.append(j); yen.append(y)
    return np.array(rows, dtype=int), np.array(cols, dtype=int), np.array(yen, dtype=float)
