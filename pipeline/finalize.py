"""検証結果を stats.json に書き出し、本番モデル一式を models/ に保存し、直近の開催日の予想JSON（結果つき）を作る。
  前提: train.py morning → prep.py morning → choose.py（予想タイプの設定）
  usage: HORSE_SCRATCH=... python finalize.py [--no-train]
"""
import os, sys, json, pickle, glob
import numpy as np
import pandas as pd
import lightgbm as lgb
import features, dataset, parse, model as M, strategy as S, publish as PB
from daily import predict_day, results_for
from train import attach_odds

SCRATCH = os.environ.get("HORSE_SCRATCH", "/tmp")
NO_TRAIN = "--no-train" in sys.argv
BACKFILL_DAYS = 10

W = pickle.load(open(os.path.join(SCRATCH, "hwf_morning.pkl"), "rb"))
Z = pickle.load(open(os.path.join(SCRATCH, "hprep_morning.pkl"), "rb"))
HAS_LIVE = os.path.exists(os.path.join(SCRATCH, "hprep_live.pkl"))
ZS = {"morning": Z}
if HAS_LIVE:
    WL = pickle.load(open(os.path.join(SCRATCH, "hwf_live.pkl"), "rb"))
    ZS["live"] = pickle.load(open(os.path.join(SCRATCH, "hprep_live.pkl"), "rb"))
    assert (ZS["live"]["T"].race_id.values == Z["T"].race_id.values).all(), "朝モデルと直前モデルで検証対象のレースが一致しません"
strategies = json.load(open(os.path.join(SCRATCH, "hstrategies.json")))
for s in strategies:
    s["label"] = S.LABEL[s["kind"]]
    s["min"] = int(s.get("fill") or s.get("min_pts") or 1)
T, years = Z["T"], Z["years"]
ys = sorted(set(years))
te, sel = years == ys[-1], (years >= Z["first_odds_year"]) & (years < ys[-1])
pmax, nrun = Z["win"].max(1), Z["mask"].sum(1)


def evaluate_set(m):
    out = {}
    new = np.cumsum(m) - 1
    for st in strategies:
        Zv = ZS[st.get("src", "morning")]
        idx, P = Zv["cand"][st["kind"]]
        O = Zv["odds"][st["kind"]]
        hr, hp, hy = Zv["hits"][st["kind"]]
        w = m[hr]
        out[st["id"]] = S.evaluate(P[m], O[m], st, Zv["win"].max(1)[m], nrun[m], (new[hr[w]], hp[w], hy[w]))
    return out


E = evaluate_set(te)
Tt = T[te].reset_index(drop=True)
dates = sorted(set(Tt.date))
di = np.searchsorted(dates, Tt.date.values)
bc = lambda x: np.bincount(di, x, len(dates)).astype(int).tolist()
rows = {sid: r for sid, (r, _, _) in E.items()}
daily = {sid: dict(races=bc(c > 0), bets=bc(c / 100), hits=bc(g > 0), ret=bc(g)) for sid, (_, c, g) in E.items()}
for sid, r in rows.items():
    print(f"TEST {sid:9s} R={r['races']:5d} pts={r['bets'] / max(r['races'], 1):.1f} hit {r['hit_rate']:.3f} roi {r['roi']:.3f}")
long_rows = {sid: r for sid, (r, _, _) in evaluate_set(sel).items()}
for sid, r in long_rows.items():
    print(f"LONG {sid:9s} R={r['races']:5d} hit {r['hit_rate']:.3f} roi {r['roi']:.3f}")
# ---- モデルの基礎精度（テスト年）: AIの本命と1番人気の比較 ----
t3 = dataset.payout_index  # noqa (未使用の警告よけ)
win = Z["win"][te]; mk = Z["mkt"][te]
RT_top3 = {rid: t for rid, t in zip(W["T"].race_id.values, W["top3"])}
top3 = np.array([RT_top3[r] for r in Tt.race_id.values])
fav, mfav = win.argmax(1), mk.argmax(1)
conf = []
pm = win.max(1)
for (rank, lo), hi in zip(PB.CONF, [1.01] + [th for _, th in PB.CONF]):
    m = (pm >= lo) & (pm < hi)
    conf.append(dict(rank=rank, share=float(m.mean()), pred=float(pm[m].mean()) if m.any() else 0, actual=float((fav[m] == top3[m, 0]).mean()) if m.any() else 0))
v = W["valid"]
d_all = W["T"].date.values
lfav = ZS["live"]["win"][te].argmax(1) if HAS_LIVE else None
model_stats = dict(win_acc=float((fav == top3[:, 0]).mean()), fav_top3=float((top3 == fav[:, None]).any(1).mean()),
                   live_win_acc=(float((lfav == top3[:, 0]).mean()) if HAS_LIVE else None),
                   live_fav_top3=(float((top3 == lfav[:, None]).any(1).mean()) if HAS_LIVE else None),
                   mkt_win_acc=float((mfav == top3[:, 0]).mean()), mkt_fav_top3=float((top3 == mfav[:, None]).any(1).mean()),
                   conf=conf, train_from=str(d_all[v].min()), train_to=str(d_all[v].max()), train_races=int(v.sum()))
print(model_stats)
old_cfg = json.load(open(os.path.join(PB.MODELS, "config.json"))) if os.path.exists(os.path.join(PB.MODELS, "config.json")) else {}
launch = old_cfg.get("launch_date", PB.now_jst().strftime("%Y-%m-%d"))
keys = ("id", "name", "label", "desc", "kind", "who", "tagline", "aim", "min", "src")
stats = dict(updated=str(d_all[v].max()), strategies=[{k: s.get(k, "") for k in keys} for s in strategies], model=model_stats, launch_date=launch,
             backtest={"from": dates[0], "to": dates[-1], "n_races": int(te.sum()), "rows": rows,
                       "long": {"from": f"{Z['first_odds_year']}-01-01", "to": f"{ys[-1]}-01-01", "n_races": int(sel.sum()), "rows": long_rows}},
             daily=dict(dates=dates, rows=daily))

# ---- 本番モデル ----
os.makedirs(PB.MODELS, exist_ok=True)
D, feats = pickle.load(open(os.path.join(SCRATCH, "hD.pkl"), "rb"))
assert feats == W["feats"]
if not NO_TRAIN:
    RT = dataset.race_table(D)
    vr = RT["T"].valid.values
    rows_ = vr[RT["ridx"]]
    new = np.cumsum(vr) - 1
    final = M.train(D[feats].values.astype(np.float32)[rows_], RT["top3"][vr], RT["mask"][vr], new[RT["ridx"][rows_]], RT["slot"][rows_],
                    feats=feats, rounds=W["rounds"])
    final.save_model(os.path.join(PB.MODELS, "model.txt"))
race = dict(n=Z["mask"].sum(1).astype(np.float32), cls=T.cls.values.astype(np.float32), surf=T.surf.values.astype(np.float32),
            dist=T["dist"].values.astype(np.float32))
for variant, Zv in ZS.items():
    for k in S.KS:
        if k == "win":
            continue
        idx, P = Zv["cand"][k]
        hr, hp, hy = Zv["hits"][k]
        X = S.payout_features(k, idx, P, Zv["win"], race, Zv["mkt"])
        S.train_payout(k, X[hr * idx.shape[1] + hp], hy).save_model(os.path.join(PB.MODELS, f"payout_{k}.txt" if variant == "morning" else f"payout_live_{k}.txt"))
cfg = dict(feats=feats, temps=W["temps"], strategies=strategies, rounds=int(W["rounds"]), launch_date=launch,
           model_tag="v" + str(d_all[v].max()).replace("-", ""), train_races=int(v.sum()), pv=int(old_cfg.get("pv", 0)) + 1)
Do = attach_odds(D)
if HAS_LIVE:
    fl = WL["feats"]
    if not NO_TRAIN or not os.path.exists(os.path.join(PB.MODELS, "model_live.txt")):
        RTl = dataset.race_table(Do)
        has = Do.groupby("race_id", sort=False)["odds"].apply(lambda x: x.notna().all()).values
        vl = RTl["T"].valid.values & has
        rows_ = vl[RTl["ridx"]]
        new = np.cumsum(vl) - 1
        M.train(Do[fl].values.astype(np.float32)[rows_], RTl["top3"][vl], RTl["mask"][vl], new[RTl["ridx"][rows_]], RTl["slot"][rows_],
                feats=fl, rounds=WL["rounds"]).save_model(os.path.join(PB.MODELS, "model_live.txt"))
    cfg.update(feats_live=fl, temps_live=WL["temps"], rounds_live=int(WL["rounds"]))
json.dump(cfg, open(os.path.join(PB.MODELS, "config.json"), "w"), ensure_ascii=False)

# ---- 直近の開催日: ブラインドモデル＋確定オッズで予想を再現し、結果で採点 ----
for f in glob.glob(os.path.join(PB.OUT, "pred", "*.json")):
    if os.path.basename(f)[:10] < launch:
        os.remove(f)
blind = lgb.Booster(model_file=os.path.join(SCRATCH, "hmodel_blind_morning.txt"))
bpay = {k: lgb.Booster(model_file=os.path.join(SCRATCH, f"hpay_blind_morning_{k}.txt")) for k in S.KS if k != "win"}
blive = None
if HAS_LIVE:
    blive = dict(booster=lgb.Booster(model_file=os.path.join(SCRATCH, "hmodel_blind_live.txt")), feats=WL["feats"], temps=WL["temps"],
                 pay={k: lgb.Booster(model_file=os.path.join(SCRATCH, f"hpay_blind_live_{k}.txt")) for k in S.KS if k != "win"})
R_, U_, P_ = parse.load("races"), parse.load("runners"), parse.load("payouts")
kinds = {st["id"]: st["kind"] for st in strategies}
bcfg = dict(temps=W["temps"], strategies=strategies)
for date in [x for x in dates if x < launch][-BACKFILL_DAYS:]:
    Dd = Do[(Do.date == date) & Do.race_id.isin(set(Tt.race_id))]
    races = predict_day(Dd, feats, blind, bpay, bcfg, PB.now_jst(), "確定", final=True, live=blive)
    res = results_for(races, R_, U_, P_)
    for rid, (pays, order, ran, places) in res.items():
        PB.apply_result(races[rid], kinds, pays, order)
        for h in races[rid]["horses"]:
            h["place"] = places.get(h["num"], 0)
    venues = {}
    for rid in sorted(races):
        vv = venues.setdefault(rid[8:10], dict(code=rid[8:10], name=parse.VENUES.get(rid[8:10], rid[8:10]), races=[]))
        vv["races"].append(races[rid])
    PB.dump(dict(date=date, venues=[venues[k] for k in sorted(venues)], generated_at=PB.now_jst().strftime("%Y-%m-%d %H:%M"), pv=cfg["pv"]),
            os.path.join(PB.OUT, "pred", f"{date}.json"))
PB.dump(stats, os.path.join(PB.OUT, "stats.json"))
PB.write_index()
print("done", launch)
