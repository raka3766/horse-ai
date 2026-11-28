"""検証の下ごしらえ: ウォークフォワード予測から、券種ごとの買い目候補・的中位置・オッズ（実/推定）をそろえる。
  単勝は実オッズ（確定）。そのほかは配当推定モデル（市場の単勝確率も入力）を年ごとのウォークフォワードで学習して推定。
  usage: python prep.py morning|live [開始年]
"""
import sys, os, pickle
import numpy as np
import pandas as pd
import model as M, strategy as S, dataset
from parse import load

SCRATCH = os.environ.get("HORSE_SCRATCH", "/tmp")
KINDS = ["win", "place", "umaren", "wide", "trio", "tierce"]


def odds_matrix(T, num):
    od = load("odds")
    R = len(T)
    long = pd.DataFrame(dict(race_id=np.repeat(T.race_id.values, M.MAXN), slot=np.tile(np.arange(M.MAXN), R), num=num.reshape(-1)))
    long = long.merge(od, on=["race_id", "num"], how="left")
    f = lambda c: long[c].values.reshape(R, M.MAXN).astype(np.float32)
    return f("odds"), f("place_min"), f("place_max")


def main(variant, y0="2019"):
    W = pickle.load(open(os.path.join(SCRATCH, f"hwf_{variant}.pkl"), "rb"))
    D, _ = pickle.load(open(os.path.join(SCRATCH, "hD.pkl"), "rb"))
    info = D.groupby("race_id", sort=False).agg(cls=("cls", "first"), surf=("surf", "first"), dist=("dist", "first")).reset_index()
    T = W["T"].merge(info, on="race_id", how="left")
    assert (T.race_id.values == W["T"].race_id.values).all()
    O, Pmin, Pmax = odds_matrix(T, W["num"])
    mask = W["mask"]
    has_od = ~np.isnan(np.where(mask, O, 1.0)).any(1) & (np.where(mask, O, 1.0) > 0).all(1)
    use = W["valid"] & ~np.isnan(W["scores"]).all(1) & has_od & (T.date.values >= f"{y0}-01-01")
    T = T[use].reset_index(drop=True)
    sc, mask, num = np.nan_to_num(W["scores"][use]), mask[use], W["num"][use]
    O, Pmin, Pmax = np.nan_to_num(O[use]), np.nan_to_num(Pmin[use]), np.nan_to_num(Pmax[use])
    print("races", len(T), T.date.min(), T.date.max(), flush=True)
    cand, win, top3p = S.candidates(sc, mask, W["temps"], KINDS)
    q = np.where(mask, 1.0 / np.maximum(O, 1.0), 0.0)
    mkt = q / q.sum(1, keepdims=True)
    race = dict(n=mask.sum(1).astype(np.float32), cls=T.cls.values.astype(np.float32), surf=T.surf.values.astype(np.float32),
                dist=T["dist"].values.astype(np.float32))
    pay = dataset.payout_index(T, num, KINDS)
    hits = {k: S.hit_positions(cand[k][0], pay[k]) for k in KINDS}
    years = T.date.str[:4].values
    odds = {}
    rows_all = np.arange(len(T))
    for k in KINDS:
        idx, P = cand[k]
        if k == "win":
            odds[k] = np.take_along_axis(O, idx, 1)          # 単勝は実オッズ
            continue
        X = S.payout_features(k, idx, P, win, race, mkt)
        K = idx.shape[1]
        hr, hp, hy = hits[k]
        est = np.zeros(idx.shape, dtype=np.float32)
        ys = sorted(set(years))
        for y in ys[1:]:
            tr = years[hr] < y
            b = S.train_payout(k, X[hr[tr] * K + hp[tr]], hy[tr])
            blk = np.flatnonzero(years == y)
            est[blk] = b.predict(X.reshape(len(T), K, -1)[blk].reshape(len(blk) * K, -1)).reshape(len(blk), K)
            if y == ys[-1]:
                b.save_model(os.path.join(SCRATCH, f"hpay_blind_{variant}_{k}.txt"))
        odds[k] = est
        te = years[hr] == ys[-1]
        pred = est[hr[te], hp[te]] * 100
        print(k, "test hits in candidates %d / %d" % (te.sum(), sum(len(x) for x, yy in zip(pay[k], years) if yy == ys[-1])),
              "mean pay %.0f est %.0f corr(log) %.3f" % (hy[te].mean(), pred.mean(), np.corrcoef(np.log(hy[te]), np.log(np.maximum(pred, 1)))[0, 1]), flush=True)
    pickle.dump(dict(T=T, cand=cand, odds=odds, hits=hits, win=win, top3=top3p, mkt=mkt, O=O, mask=mask, num=num, years=years,
                     first_odds_year=sorted(set(years))[1]), open(os.path.join(SCRATCH, f"hprep_{variant}.pkl"), "wb"), protocol=4)


if __name__ == "__main__":
    main(sys.argv[1], *(sys.argv[2:3]))
