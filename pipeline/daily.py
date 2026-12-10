"""1時間ごとの自動処理（競馬）。
  1. 直近の成績ページを取り込む（結果・払戻）
  2. 出馬表（今日〜次の開催日）を取り込み、AIの評価を公開
  3. 単勝オッズが出ているレースは買い目を出す（発走まで1時間ごとに更新、発走後は固定）
  4. 終わったレースを採点し、成績を更新
"""
import os, re, json, datetime as dt
import numpy as np
import pandas as pd
import jra, parse, features, dataset, crawl_odds, model as M, strategy as S, publish as PB

LOOKBACK_DAYS = 9
CLOSE_MIN = 2          # 発走の何分前に買い目を固定するか


def fetch_results(now):
    """直近の成績ページを取得（今日・昨日は取り直す）。戻り値: 更新したキー"""
    params, cur = jra.month_params()
    today = now.strftime("%Y%m%d")
    since = (now - dt.timedelta(days=LOOKBACK_DAYS)).strftime("%Y%m%d")
    months = sorted({since[:6], today[:6]})
    keys = []
    for ym in months:
        if ym not in params:
            continue
        kind = "pw01skl00" if ym >= cur else "pw01skl10"
        page = jra.post("/JRADB/accessS.html", f"{kind}{ym}/{params[ym]}") or ""
        for srl in jra.actions(page, "pw01srl[01]0"):
            key = srl.split("/")[0][9:]
            d = key[10:18]
            if not (since <= d <= today):
                continue
            fresh = d >= (now - dt.timedelta(days=1)).strftime("%Y%m%d")
            if jra.load_raw("ses", key) and not fresh:
                continue
            sel = jra.post("/JRADB/accessS.html", srl) or ""
            ses = [c for c in jra.actions(sel, "pw01ses[01]0") if c.split("/")[0][9:] == key]
            page2 = jra.post("/JRADB/accessS.html", ses[0] if ses else jra.ses_from_srl(srl))
            if page2 and "race_result_unit" in page2:
                jra.save_raw("ses", key, page2)
                keys.append(key)
    return keys


def fetch_entries(now):
    """出馬表（今日以降）→ (races DataFrame, runners DataFrame)。当日は単勝オッズ・馬体重つき。"""
    top = jra.post("/JRADB/accessD.html", "pw01dli00/F3") or ""
    R, U = [], []
    today = now.strftime("%Y%m%d")
    for drl in jra.actions(top, "pw01drl[01]0"):
        key = drl.split("/")[0][9:]
        if key[10:18] < today:
            continue
        sel = jra.post("/JRADB/accessD.html", drl) or ""
        des = [c for c in jra.actions(sel, "pw01des[01][01]") if c.split("/")[0][9:] == key]
        if not des:
            continue
        page = jra.post("/JRADB/accessD.html", des[0])
        if not page:
            continue
        a, b = parse.parse_des(page, key)
        R += a; U += b
    return pd.DataFrame(R), pd.DataFrame(U)


def minutes_to(date, start, now):
    try:
        t = dt.datetime.strptime(f"{date} {start}", "%Y-%m-%d %H:%M").replace(tzinfo=PB.JST)
    except ValueError:
        return 9999
    return (t - now).total_seconds() / 60


def _ok(x):
    """欠損（None・NaN）でなければ True"""
    return x is not None and x == x


def horse_rows(Dr, win, top3, mkt, win0=None):
    f = lambda x, n=2: (round(float(x), n) if _ok(x) else None)
    i = lambda x: (int(x) if _ok(x) else None)
    out = []
    for k, r in enumerate(Dr.itertuples()):
        out.append(dict(num=int(r.num), frame=i(r.frame) or 0, name=r.horse, sa=f"{r.sex}{i(r.age) if _ok(r.age) else ''}",
                        carried=f(r.carried, 1), jockey=str(r.jockey), jm=r.jmark if isinstance(r.jmark, str) else "", trainer=str(r.trainer),
                        win=round(float(win[k]), 4), top3=round(float(top3[k]), 4),
                        win0=(round(float(win0[k]), 4) if win0 is not None else round(float(win[k]), 4)),
                        odds=f(r.odds, 1), mkt=(round(float(mkt[k]), 4) if mkt is not None else None),
                        bw=i(r.bw), bwd=i(r.bw_diff),
                        runs=i(r.h_n) or 0, sp=f(r.sp_m3), top3r=f(r.h_top3, 3), l3=f(r.l3_m3, 3), jt3=f(r.j_top3, 3),
                        days=i(r.h_days), cls_up=f(r.cls_up), dist_n=i(r.dist_n) or 0, last=f(r.pn1)))
    return out


def _variant(Dd, RT, feats, booster, temps, pay, Om, mkt, race, prefix=""):
    """1つのモデル（朝 or 直前）で、スコア→買い目候補→オッズ（単勝は実、他は推定）を作る"""
    mask = RT["mask"]
    sc = np.zeros(mask.shape)
    sc[RT["ridx"], RT["slot"]] = booster.predict(Dd[feats].values.astype(np.float32))
    cand, win, top3 = S.candidates(sc, mask, temps)
    odds = {}
    for k in S.KS:
        idx, P = cand[k]
        if k == "win":
            odds[k] = np.take_along_axis(Om, idx, 1)
        elif k in pay:
            odds[k] = pay[k].predict(S.payout_features(k, idx, P, win, race, mkt)).reshape(idx.shape)
    return dict(cand=cand, win=win, top3=top3, odds=odds)


def predict_day(Dd, feats, booster, pay, cfg, now, odds_at, final=False, live=None):
    """1日分の予想を作る。戻り値 {race_id: race dict}
    朝モデル（成績のみ）は常に計算。単勝オッズがそろったレースは直前モデル（オッズ・馬体重込み）も計算し、
    表示する確率は直前モデル、買い目は各予想タイプが検証で選んだ側のモデル（st["src"]）で作る。
    live: dict(booster, feats, temps, pay) または None"""
    RT = dataset.race_table(Dd)
    mask, num = RT["mask"], RT["num"]
    Om = np.zeros(mask.shape, dtype=np.float32)
    Om[RT["ridx"], RT["slot"]] = np.nan_to_num(Dd["odds"].values.astype(np.float32))
    has_od = (np.where(mask, Om, 1.0) > 0).all(1)
    q = np.where(mask & (Om > 0), 1.0 / np.maximum(Om, 1.0), 0.0)
    mkt = q / np.maximum(q.sum(1, keepdims=True), 1e-9)
    info = Dd.groupby("race_id", sort=False).first()
    race = dict(n=mask.sum(1).astype(np.float32), cls=info["cls"].values.astype(np.float32), surf=info["surf"].values.astype(np.float32),
                dist=info["dist"].values.astype(np.float32))
    V = {"morning": _variant(Dd, RT, feats, booster, cfg["temps"], pay, Om, mkt, race)}
    if live is not None and has_od.any():
        V["live"] = _variant(Dd, RT, live["feats"], live["booster"], live["temps"], live["pay"], Om, mkt, race)
    out = {}
    for i, (rid, Dr) in enumerate(Dd.groupby("race_id", sort=False)):
        n = int(mask[i].sum())
        if n < 5 or n > M.MAXN:
            continue
        h = info.loc[rid]
        show = V["live"] if ("live" in V and has_od[i]) else V["morning"]
        win, top3, win0 = show["win"][i], show["top3"][i], V["morning"]["win"][i]
        horses = horse_rows(Dr, win, top3, mkt[i] if has_od[i] else None, win0)
        summary, comment = PB.race_comment(None, horses, win[:n], top3[:n], mkt[i][:n] if has_od[i] else None, win0[:n])
        r = dict(id=rid, rno=int(h["rno"]), rname=str(h["rname"]), start=str(h["start"]), grade=str(h["grade"]) if isinstance(h["grade"], str) else "",
                 cond=f"{h['category']} {h['class']}", course=f"{h['surface']}{int(h['dist'])}m", turn=str(h["turn"]), n=n,
                 conf=PB.conf_rank(float(win.max())), fav=int(num[i][int(win.argmax())]), horses=horses, summary=summary, comment=comment,
                 picks={}, why={}, odds_at=(odds_at if has_od[i] else None), live=bool("live" in V and has_od[i]))
        if has_od[i]:
            r["top"] = {}
            for k in ("tierce", "trio", "wide"):
                idx, P = show["cand"][k]
                r["top"][k] = [dict(c=PB.combo_str(k, M.COMBOS[k][idx[i, j]], num[i]), p=round(float(P[i, j]), 4), o=round(float(show["odds"][k][i, j]), 1)) for j in range(6)]
            for st in cfg["strategies"]:
                src = V.get(st.get("src", "morning"))
                if src is None:
                    r["picks"][st["id"]] = []
                    r["why"][st["id"]] = dict(s="直前モデルの準備待ち。", d="このタイプは直前モデルで買い目を作ります。")
                    continue
                idx, P = src["cand"][st["kind"]]
                picks, near = PB.make_picks(st, idx[i], P[i], src["odds"][st["kind"]][i], float(src["win"][i].max()), n, num[i])
                r["picks"][st["id"]] = picks
                r["why"][st["id"]] = PB.pick_comment(st, picks, near, "確定" if final else odds_at)
        out[rid] = r
    return out


def results_for(day_races, R, U, P):
    """採点用: {race_id: (payouts dict, order, 出走した馬番の集合)}"""
    ids = set(day_races)
    out = {}
    Pp = P[P.race_id.isin(ids)]
    Uu = U[U.race_id.isin(ids)]
    for rid, g in Uu.groupby("race_id"):
        fin = g[g.place > 0].sort_values(["place", "num"])
        if len(fin) < 3:
            continue
        pays = {}
        for kind, combo, yen in zip(*(Pp[Pp.race_id == rid][c].values for c in ("kind", "combo", "yen"))):
            pays.setdefault(kind, []).append((str(combo), int(yen)))
        if "win" not in pays:
            continue
        ran = set(int(x) for x in g[~g.status.fillna("").isin(["取消", "除外"])].num)
        out[rid] = (pays, [int(x) for x in fin.num.values[:3]], ran, {int(n): int(p) for n, p in zip(g.num, g.place)})
    return out


def main():
    now = PB.now_jst()
    today = now.strftime("%Y-%m-%d")
    keys = fetch_results(now)
    if keys:
        print("results updated:", parse.update(keys), "races")
        try:
            crawl_odds.main(int(today[:4]), int(today[:4]))       # 終わったレースの確定オッズを蓄積（将来の検証・学習用）
        except Exception as e:
            print("odds archive failed:", e)
    er, eu = fetch_entries(now)
    if len(er):
        # 馬番が決まる前の出馬表（木曜の発表直後など）は馬が読めないので、馬番が出てから予想する
        er = er[er.race_id.isin(set(eu.race_id) if len(eu) else set())]
    print("entries:", len(er), "races", sorted(set(er.date)) if len(er) else "")
    D, feats0 = features.build((er, eu) if len(er) else None)
    booster, pay, cfg = PB.load_models()
    feats = cfg["feats"]
    assert feats == feats0, "特徴量の定義がモデルと一致しません"
    live = PB.load_live(cfg)
    kinds = {st["id"]: st["kind"] for st in cfg["strategies"]}
    sids = list(kinds)
    R, U, P = parse.load("races"), parse.load("runners"), parse.load("payouts")
    stats = json.load(open(os.path.join(PB.OUT, "stats.json")))
    changed = False
    dates = sorted(set(er.date)) if len(er) else []
    recent = sorted({os.path.basename(f)[:10] for f in __import__("glob").glob(os.path.join(PB.OUT, "pred", "*.json"))
                     if os.path.basename(f)[:10] >= (now - dt.timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%d")})
    for date in sorted(set(dates) | set(recent)):
        path = os.path.join(PB.OUT, "pred", f"{date}.json")
        day = json.load(open(path)) if os.path.exists(path) else dict(date=date, venues=[])
        before = json.dumps(day, sort_keys=True)
        old = {r["id"]: r for v in day["venues"] for r in v["races"]}
        if date in dates:
            Dd = D[(D.date == date) & D.race_id.isin(set(er.race_id))]
            new = predict_day(Dd, feats, booster, pay, cfg, now, now.strftime("%H:%M"), live=live) if len(Dd) else {}
            for rid, r in new.items():
                o = old.get(rid)
                if o and ("result" in o or minutes_to(date, o["start"], now) <= CLOSE_MIN):
                    continue                       # 発走後・確定後は変えない
                if o and o.get("picks") and not r["picks"]:
                    r["picks"], r["why"], r["odds_at"] = o["picks"], o["why"], o.get("odds_at")   # オッズが一時的に取れなくても買い目は残す
                    if "top" in o:
                        r["top"] = o["top"]
                old[rid] = r
        res = results_for(old, R, U, P)
        for rid, (pays, order, ran, places) in res.items():
            r = old[rid]
            if "result" in r:
                continue
            scratched = {h["num"] for h in r["horses"]} - ran
            PB.apply_result(r, kinds, pays, order, scratched)
            for h in r["horses"]:
                h["place"] = places.get(h["num"], 0)
        venues = {}
        for rid in sorted(old):
            v = venues.setdefault(rid[8:10], dict(code=rid[8:10], name=parse.VENUES.get(rid[8:10], rid[8:10]), races=[]))
            v["races"].append(old[rid])
        day["venues"] = [venues[k] for k in sorted(venues)]
        if not day["venues"]:
            continue
        if json.dumps(day, sort_keys=True) != before:
            day["generated_at"] = now.strftime("%Y-%m-%d %H:%M")
            PB.dump(day, path)
            changed = True
        row = PB.day_row(day, sids)
        if row and date >= cfg["launch_date"]:
            PB.upsert_daily(stats, date, row)
    if changed:
        PB.dump(stats, os.path.join(PB.OUT, "stats.json"))
        PB.write_index()
    print("changed" if changed else "no change")


if __name__ == "__main__":
    main()
