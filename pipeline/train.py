"""時系列ウォークフォワード学習（競馬）。

  年ごとのブロックkの予測は「その年より前」のデータだけで学習したモデルが出す。
  usage: python train.py morning|live TE0    morning: 朝の情報のみ / live: 単勝オッズ・馬体重・馬場も使う
"""
import sys, os, pickle, time
import numpy as np
import pandas as pd
import features, dataset, model as M
from parse import load

SCRATCH = os.environ.get("HORSE_SCRATCH", "/tmp")
EDGES = ["2019-01-01", "2020-01-01", "2021-01-01", "2022-01-01", "2023-01-01", "2024-01-01", "2025-01-01", "2026-01-01"]


def attach_odds(D):
    od = load("odds")
    D = D.drop(columns=[c for c in ("odds", "place_min", "place_max") if c in D]).merge(od, on=["race_id", "num"], how="left")
    D["lodds"] = np.log(D["odds"].where(D["odds"] > 0))
    inv = 1.0 / D["odds"].where(D["odds"] > 0)
    D["mkt"] = inv / inv.groupby(D["race_id"], sort=False).transform("sum")
    D["pop_now"] = D.groupby("race_id", sort=False)["odds"].rank(method="min")
    D["mkt_rk"] = D["pop_now"] / D["n"]
    return D


def main(variant, TE0):
    cache = os.path.join(SCRATCH, "hD.pkl")
    if os.path.exists(cache):
        D, feats = pickle.load(open(cache, "rb"))
    else:
        D, feats = features.build()
        pickle.dump((D, feats), open(cache, "wb"), protocol=4)
    if variant == "live":
        D = attach_odds(D)
        feats = feats + features.LIVE
    RT = dataset.race_table(D)
    T, mask, top3 = RT["T"], RT["mask"], RT["top3"]
    X = D[feats].values.astype(np.float32)
    ridx, slot = RT["ridx"], RT["slot"]
    d = T.date.values
    v = T.valid.values
    if variant == "live":   # オッズのないレースは学習・評価から外す
        has_od = D.groupby("race_id", sort=False)["odds"].apply(lambda x: x.notna().all()).values
        v = v & has_od
    edges = [e for e in EDGES if e < TE0] + [TE0, "9999"]
    par = dict(num_threads=int(os.environ.get("HORSE_THREADS", 4)))
    print(variant, "races", v.sum(), d.min(), d.max(), "feats", len(feats), flush=True)

    def sub(rmask):
        """レースの真偽配列 → (X行, top3, mask, ridx(詰め直し), slot)"""
        rows = rmask[ridx]
        new = np.cumsum(rmask) - 1
        return X[rows], top3[rmask], mask[rmask], new[ridx[rows]], slot[rows]

    lo, hi = edges[-3], edges[-2]
    tr, va = v & (d < lo), v & (d >= lo) & (d < hi)
    t = time.time()
    a, b = sub(tr), sub(va)
    m_last = M.train(*a, valid=b, feats=feats, params=par)
    rounds = m_last.best_iteration
    print("rounds", rounds, "pl %.5f" % m_last.best_score["valid_0"]["pl"], round(time.time() - t), "s", flush=True)

    scores = np.full(mask.shape, np.nan)
    for k in range(len(edges) - 1):
        lo, hi = edges[k], edges[k + 1]
        blk = (d >= lo) & (d < hi)
        if lo == edges[-3]:
            mk = m_last
        else:
            t = time.time()
            mk = M.train(*sub(v & (d < lo)), feats=feats, rounds=rounds, params=par)
            print("block", lo, "train", (v & (d < lo)).sum(), round(time.time() - t), "s", flush=True)
        rows = blk[ridx]
        scores[ridx[rows], slot[rows]] = mk.predict(X[rows])
        if lo == TE0:
            mk.save_model(os.path.join(SCRATCH, f"hmodel_blind_{variant}.txt"))
    oof = v & (d >= edges[0]) & (d < TE0)
    s0 = np.nan_to_num(scores)
    temps = M.fit_temps(s0[oof], top3[oof], mask[oof])
    print("temps", [round(x, 3) for x in temps], flush=True)
    pickle.dump(dict(scores=scores, T=T, mask=mask, top3=top3, num=RT["num"], place=RT["place"], temps=temps, feats=feats,
                     rounds=rounds, edges=edges, TE0=TE0, valid=v), open(os.path.join(SCRATCH, f"hwf_{variant}.pkl"), "wb"), protocol=4)
    rows = np.arange(mask.shape[0])
    for nm, msk in (("oof", oof), ("test", v & (d >= TE0))):
        s, t3, mk_ = s0[msk], top3[msk], mask[msk]
        p1 = M._stage_probs(s * temps[0], mk_)
        fav = p1.argmax(1)
        r = np.arange(len(s))
        print(nm, len(s), "nll1 %.4f" % -np.log(p1[r, t3[:, 0]]).mean(), "win_acc %.4f" % (fav == t3[:, 0]).mean(),
              "fav_top3 %.4f" % (t3 == fav[:, None]).any(1).mean(), "pl", [round(x, 4) for x in M.pl_loss(s, t3, mk_, temps)], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
