"""特徴量生成（競馬）。

各出走について「その日より前」の成績だけから特徴量を作る（当日の結果は使わない）。
  朝の情報: 馬の過去走（スピード指数・着順・上がり・脚質・クラス・間隔・条件別成績）、騎手・調教師の成績、枠、斤量など
  直前情報: 単勝オッズ・人気、馬体重、馬場状態（LIVE に列挙。朝の予想モデルには入れない）
"""
import math
import numpy as np
import pandas as pd
from parse import load

MAXN = 18
SURF = {"芝": 0, "ダート": 1, "障害": 2}
GOING = {"良": 0, "稍重": 1, "重": 2, "不良": 3}
CLASSES = [("新馬", 1), ("未勝利", 1), ("未出走", 1), ("1勝", 2), ("500万", 2), ("2勝", 3), ("1000万", 3), ("3勝", 4), ("1600万", 4), ("オープン", 5)]
JMARK = {"☆": 1, "△": 2, "▲": 3, "◇": 4, "★": 4}
G_H, G_J, G_T = 0.80, 0.995, 0.99     # 馬・騎手・調教師の成績の忘却率（1走ごと）


def class_level(cls, grade):
    lv = 0
    for k, v in CLASSES:
        if k in str(cls):
            lv = v
            break
    g = str(grade)
    return lv + (3 if g == "G1" else 2 if g == "G2" else 1 if g == "G3" else 0.5 if g and g != "nan" else 0)


def merged(entries=None):
    """成績（＋これから走る出馬表 entries=(races, runners)）を1行=1出走の表にまとめる"""
    R, U = load("races"), load("runners")
    if entries is not None:
        er, eu = entries
        er, eu = er[~er.race_id.isin(R.race_id)], eu[~eu.race_id.isin(R.race_id)]
        R, U = pd.concat([R, er], ignore_index=True), pd.concat([U, eu], ignore_index=True)
    U = U[~U["status"].fillna("").isin(["取消", "除外"])]
    if "scratched" in U:
        U = U[U["scratched"].fillna(0) == 0]
    D = U.merge(R, on="race_id", how="inner")
    D = D[D["surface"] != "障害"]
    # 出馬表だけの日は馬体重・オッズなどが空（None）で入ってくるので、数値列は必ず数値型にそろえる
    for c in ("bw", "bw_diff", "odds", "carried", "age", "frame", "num", "pop", "time", "last3f", "c_first", "c_last", "place"):
        if c in D:
            D[c] = pd.to_numeric(D[c], errors="coerce")
    D["has_result"] = D["place"].notna() & (D["time"].notna() | (D["place"].fillna(0) == 0) & D["status"].fillna("").ne(""))
    D = D.sort_values(["date", "race_id", "num"]).reset_index(drop=True)
    D["n"] = D.groupby("race_id")["num"].transform("size")
    D["surf"] = D["surface"].map(SURF).astype(float)
    D["going"] = np.where(D["surf"] == 0, D["going_turf"], D["going_dirt"])
    D["going_n"] = pd.Series(D["going"]).map(GOING).astype(float).values
    D["cls"] = [class_level(c, g) for c, g in zip(D["class"], D["grade"])]
    D["lprize"] = np.log1p(D["prize1"].fillna(500))
    return D


HIST = ["h_n", "h_days", "h_run365", "sp1", "sp2", "sp3", "sp_best5", "sp_m3", "sp_ew", "sp_best_surf", "sp_best_dist",
        "pn1", "pn_m3", "h_win", "h_top3", "mg1", "mg_m3", "l3_1", "l3_m3", "l3rel_m3", "cf_m3", "pr1", "pr_m3", "cls_up",
        "pop1", "pop_m3", "vs_pop", "d_dist", "same_surf", "surf_n", "surf_top3", "dist_n", "dist_top3", "ven_n", "ven_top3",
        "bw_last", "d_carried", "same_jockey", "jh_n", "jh_top3",
        "j_n", "j_win", "j_top3", "j_surf_top3", "j_form", "t_n", "t_win", "t_top3", "sp_wet", "wet_n"]


def history_features(D):
    n = len(D)
    out = np.full((n, len(HIST)), np.nan, dtype=np.float32)
    ix = {c: i for i, c in enumerate(HIST)}
    dates = pd.to_datetime(D["date"]).values.astype("datetime64[D]").astype(np.int64)
    hid, jid, tid = D["horse_id"].values, D["jockey_id"].values, D["trainer_id"].values
    name = D["horse"].values
    surf, dist, ven, going = D["surf"].values, D["dist"].values.astype(float), D["venue"].values, D["going_n"].values
    nrun, place, time_, l3f = D["n"].values.astype(float), D["place"].values, D["time"].values, D["last3f"].values
    cf, pop, bw, carried, lpr, cls = D["c_first"].values, D["pop"].values, D["bw"].values, D["carried"].values, D["lprize"].values, D["cls"].values
    has, rid = D["has_result"].values, D["race_id"].values
    horses, jocks, trains, jh, par = {}, {}, {}, {}, {}
    starts = np.concatenate([[0], np.flatnonzero(np.diff(dates)) + 1])
    ends = np.concatenate([starts[1:], [n]])
    shr = lambda s, w, p, k=3.0: (s + k * p) / (w + k)
    for s, e in zip(starts, ends):
        d = dates[s]
        for i in range(s, e):
            o = out[i]
            key = hid[i] if isinstance(hid[i], str) and hid[i] else "n:" + str(name[i])
            H = horses.get(key)
            if H:
                runs = H["runs"]       # 新しい順: (日, surf, dist, 場, going, pn, speed, mg, l3rank, l3rel, cf, lprize, pop_n, vs_pop, bw, carried, jockey)
                o[ix["h_n"]] = H["n"]
                o[ix["h_days"]] = min(d - runs[0][0], 400)
                o[ix["h_run365"]] = sum(1 for r in runs if d - r[0] <= 365)
                sp = [r[6] for r in runs if r[6] == r[6]]
                for k, c in enumerate(("sp1", "sp2", "sp3")):
                    if len(sp) > k:
                        o[ix[c]] = sp[k]
                if sp:
                    o[ix["sp_best5"]] = max(sp[:5]); o[ix["sp_m3"]] = sum(sp[:3]) / len(sp[:3])
                    w = [0.7 ** k for k in range(len(sp))]
                    o[ix["sp_ew"]] = sum(a * b for a, b in zip(sp, w)) / sum(w)
                ss = [r[6] for r in runs if r[1] == surf[i] and r[6] == r[6]]
                if ss:
                    o[ix["sp_best_surf"]] = max(ss[:5])
                sd = [r[6] for r in runs if r[1] == surf[i] and abs(r[2] - dist[i]) <= 0.2 * dist[i] and r[6] == r[6]]
                if sd:
                    o[ix["sp_best_dist"]] = max(sd[:5])
                sw = [r[6] for r in runs if r[1] == surf[i] and r[4] >= 2 and r[6] == r[6]]
                o[ix["wet_n"]] = len(sw)
                if sw:
                    o[ix["sp_wet"]] = max(sw[:5])
                m3 = lambda j: (lambda v: sum(v) / len(v) if v else np.nan)([r[j] for r in runs[:3] if r[j] == r[j]])
                o[ix["pn1"]] = runs[0][5]; o[ix["pn_m3"]] = m3(5)
                o[ix["h_win"]] = shr(H["win"], H["w"], 0.07); o[ix["h_top3"]] = shr(H["top3"], H["w"], 0.22)
                o[ix["mg1"]] = runs[0][7]; o[ix["mg_m3"]] = m3(7)
                o[ix["l3_1"]] = runs[0][8]; o[ix["l3_m3"]] = m3(8); o[ix["l3rel_m3"]] = m3(9)
                o[ix["cf_m3"]] = m3(10)
                o[ix["pr1"]] = runs[0][11]; o[ix["pr_m3"]] = m3(11); o[ix["cls_up"]] = lpr[i] - o[ix["pr_m3"]]
                o[ix["pop1"]] = runs[0][12]; o[ix["pop_m3"]] = m3(12); o[ix["vs_pop"]] = m3(13)
                o[ix["d_dist"]] = dist[i] - runs[0][2]; o[ix["same_surf"]] = float(runs[0][1] == surf[i])
                a = [r[5] for r in runs if r[1] == surf[i]]
                o[ix["surf_n"]] = len(a); o[ix["surf_top3"]] = shr(sum(1 for x in a if x <= 3.01 / 14), len(a), 0.22) if True else 0
                a = [r for r in runs if r[1] == surf[i] and abs(r[2] - dist[i]) <= 0.2 * dist[i]]
                o[ix["dist_n"]] = len(a); o[ix["dist_top3"]] = shr(sum(r[17] for r in a), len(a), 0.22)
                a = [r for r in runs if r[3] == ven[i]]
                o[ix["ven_n"]] = len(a); o[ix["ven_top3"]] = shr(sum(r[17] for r in a), len(a), 0.22)
                a = [r for r in runs if r[1] == surf[i]]
                o[ix["surf_top3"]] = shr(sum(r[17] for r in a), len(a), 0.22)
                o[ix["bw_last"]] = runs[0][14]
                o[ix["d_carried"]] = carried[i] - runs[0][15] if carried[i] == carried[i] and runs[0][15] == runs[0][15] else np.nan
                o[ix["same_jockey"]] = float(runs[0][16] == jid[i])
            else:
                o[ix["h_n"]] = 0
            q = jh.get((key, jid[i]))
            o[ix["jh_n"]] = q[0] if q else 0
            if q:
                o[ix["jh_top3"]] = q[1] / q[0]
            J = jocks.get(jid[i])
            if J:
                o[ix["j_n"]] = J[0]; o[ix["j_win"]] = shr(J[1], J[0], 0.07, 20); o[ix["j_top3"]] = shr(J[2], J[0], 0.22, 20)
                k = 3 + int(surf[i]) * 2
                o[ix["j_surf_top3"]] = shr(J[k + 1], J[k], 0.22, 20)
                o[ix["j_form"]] = shr(J[8], J[7], 0.22, 10)
            else:
                o[ix["j_n"]] = 0
            Tn = trains.get(tid[i])
            if Tn:
                o[ix["t_n"]] = Tn[0]; o[ix["t_win"]] = shr(Tn[1], Tn[0], 0.07, 20); o[ix["t_top3"]] = shr(Tn[2], Tn[0], 0.22, 20)
            else:
                o[ix["t_n"]] = 0
        # ---- この日の結果で状態を更新 ----
        j = s
        day_res = {}                     # (場, surf) → その日の馬場差（1000mあたり秒）
        races = []
        while j < e:
            k = j
            while k < e and rid[k] == rid[j]:
                k += 1
            if has[j:k].any():
                races.append((j, k))
            j = k
        for (a, b) in races:
            t = np.array([time_[i] for i in range(a, b) if place[i] and place[i] > 0 and time_[i] == time_[i]])
            if len(t) < 3:
                continue
            pk = (ven[a], surf[a], dist[a])
            P = par.get(pk)
            top = np.sort(t)[: max(3, len(t) // 2)].mean()
            if P and P[0] >= 5:
                day_res.setdefault((ven[a], surf[a]), []).append((top - P[1] / P[0]) / dist[a] * 1000)
        var = {k2: float(np.median(v)) for k2, v in day_res.items()}
        for (a, b) in races:
            fin = [i for i in range(a, b) if place[i] and place[i] > 0 and time_[i] == time_[i]]
            if len(fin) < 3:
                continue
            t = np.array([time_[i] for i in fin])
            win_t = t.min()
            pk = (ven[a], surf[a], dist[a])
            P = par.get(pk)
            top = np.sort(t)[: max(3, len(t) // 2)].mean()
            base = (P[1] / P[0] + var.get((ven[a], surf[a]), 0.0) * dist[a] / 1000) if P and P[0] >= 5 else None
            l3 = np.array([l3f[i] for i in fin if l3f[i] == l3f[i]])
            l3m = l3.mean() if len(l3) else np.nan
            l3sorted = np.sort(l3)
            N = float(b - a)
            for i in range(a, b):
                if not has[i]:
                    continue
                key = hid[i] if isinstance(hid[i], str) and hid[i] else "n:" + str(name[i])
                fin_ok = place[i] and place[i] > 0
                pl = float(place[i]) if fin_ok else N
                pn = pl / N
                spd = ((base - time_[i]) / (0.012 * base)) if (base and fin_ok and time_[i] == time_[i]) else np.nan
                mg = min(time_[i] - win_t, 5.0) if fin_ok and time_[i] == time_[i] else 5.0
                l3r = (np.searchsorted(l3sorted, l3f[i]) + 1) / max(len(l3sorted), 1) if l3f[i] == l3f[i] and len(l3sorted) else np.nan
                l3rel = (l3m - l3f[i]) if l3f[i] == l3f[i] else np.nan
                cfn = cf[i] / N if cf[i] == cf[i] else np.nan
                popn = pop[i] / N if pop[i] == pop[i] else np.nan
                vsp = (pop[i] - pl) / N if pop[i] == pop[i] else np.nan
                t3 = float(pl <= 3 and fin_ok)
                w1 = float(pl == 1 and fin_ok)
                H = horses.get(key)
                if H is None:
                    H = horses[key] = dict(runs=[], n=0, w=0.0, win=0.0, top3=0.0)
                H["runs"].insert(0, (d, surf[i], dist[i], ven[i], going[i] if going[i] == going[i] else 0, pn, spd, mg, l3r, l3rel, cfn,
                                     lpr[i], popn, vsp, bw[i], carried[i], jid[i], t3))
                del H["runs"][12:]
                H["n"] += 1
                H["w"] = H["w"] * G_H + 1; H["win"] = H["win"] * G_H + w1; H["top3"] = H["top3"] * G_H + t3
                q = jh.get((key, jid[i]))
                if q is None:
                    q = jh[(key, jid[i])] = [0, 0.0]
                q[0] += 1; q[1] += t3
                J = jocks.get(jid[i])
                if J is None:
                    J = jocks[jid[i]] = [0.0] * 9
                J[0] = J[0] * G_J + 1; J[1] = J[1] * G_J + w1; J[2] = J[2] * G_J + t3
                k = 3 + int(surf[i]) * 2
                J[k] = J[k] * G_J + 1; J[k + 1] = J[k + 1] * G_J + t3
                J[7] = J[7] * 0.97 + 1; J[8] = J[8] * 0.97 + t3
                Tn = trains.get(tid[i])
                if Tn is None:
                    Tn = trains[tid[i]] = [0.0] * 3
                Tn[0] = Tn[0] * G_T + 1; Tn[1] = Tn[1] * G_T + w1; Tn[2] = Tn[2] * G_T + t3
            # 基準タイムの更新（馬場差を除いた上位馬の平均）
            adj = top - var.get((ven[a], surf[a]), 0.0) * dist[a] / 1000 if P and P[0] >= 5 else top
            if P is None:
                P = par[pk] = [0.0, 0.0]
            P[0] = P[0] * 0.995 + 1; P[1] = P[1] * 0.995 + adj
    return out


REL = ["sp1", "sp_best5", "sp_m3", "sp_ew", "sp_best_surf", "sp_best_dist", "pn_m3", "h_top3", "mg_m3", "l3_m3", "l3rel_m3",
       "pr_m3", "pop_m3", "j_top3", "j_win", "t_top3", "carried", "h_n", "cf_m3", "h_days"]
LIVE = ["lodds", "mkt", "pop_now", "bw", "bw_diff", "going_n", "mkt_rk"]


def build(entries=None):
    """戻り値: (DataFrame, 朝の特徴量リスト)。直前情報の列は D.attrs['live_feats']"""
    D = merged(entries)
    Hf = history_features(D)
    D = pd.concat([D, pd.DataFrame(Hf, columns=HIST, index=D.index)], axis=1)
    D["sex_n"] = D["sex"].map({"牡": 0, "牝": 1, "せん": 2, "セ": 2}).astype(float)
    D["jmark_n"] = D["jmark"].map(JMARK).fillna(0).astype(float)
    D["venue_n"] = D["venue"].astype(float)
    D["turn_n"] = D["turn"].map({"右": 0, "左": 1, "直": 2}).astype(float)
    D["wrule_n"] = D["wrule"].map({"馬齢": 0, "定量": 1, "別定": 2, "ハンデ": 3}).astype(float)
    D["cat_n"] = D["category"].astype(str).str.extract(r"(\d)")[0].astype(float)
    D["month"] = pd.to_datetime(D["date"]).dt.month.astype(float)
    D["gate_rel"] = (D["num"] - 1) / (D["n"] - 1).clip(lower=1)
    D["debut"] = (D["h_n"] == 0).astype(float)
    g = D.groupby("race_id", sort=False)
    D["n_debut"] = g["debut"].transform("sum")
    feats = ["n", "dist", "surf", "venue_n", "turn_n", "cls", "lprize", "wrule_n", "cat_n", "month", "rno",
             "num", "frame", "gate_rel", "sex_n", "age", "carried", "jmark_n", "debut", "n_debut"] + HIST
    new = {}
    for c in REL:
        mu, sd = g[c].transform("mean"), g[c].transform("std")
        new[c + "_z"] = (D[c] - mu) / sd.replace(0, np.nan)
        new[c + "_rk"] = g[c].rank(ascending=False, method="average") / D["n"]
        feats += [c + "_z", c + "_rk"]
    D = pd.concat([D, pd.DataFrame(new, index=D.index)], axis=1)
    # ---- 直前情報 ----
    if "odds" not in D:
        D["odds"] = np.nan
    D["lodds"] = np.log(D["odds"].where(D["odds"] > 0))
    inv = 1.0 / D["odds"].where(D["odds"] > 0)
    D["mkt"] = inv / inv.groupby(D["race_id"], sort=False).transform("sum")
    D["pop_now"] = D.groupby("race_id", sort=False)["odds"].rank(method="min")
    D["mkt_rk"] = D["pop_now"] / D["n"]
    D.attrs["live_feats"] = LIVE
    return D, feats


def to_padded(D, cols):
    """(R, 18, F) にそろえる。戻り値: X, mask, 各行→(race index, slot)"""
    rid = D["race_id"].values
    ridx = np.concatenate([[0], np.cumsum(rid[1:] != rid[:-1])])
    slot = D.groupby("race_id", sort=False).cumcount().values
    R = ridx[-1] + 1
    X = np.full((R, MAXN, len(cols)), np.nan, dtype=np.float32)
    ok = slot < MAXN
    X[ridx[ok], slot[ok]] = D[cols].values.astype(np.float32)[ok]
    mask = np.zeros((R, MAXN), dtype=bool)
    mask[ridx[ok], slot[ok]] = True
    return X, mask, ridx, slot


if __name__ == "__main__":
    import time
    t = time.time()
    D, feats = build()
    print(D.shape, len(feats), round(time.time() - t), "s")
    print(D[feats].describe().T[["count", "mean", "min", "max"]].round(3).to_string())
