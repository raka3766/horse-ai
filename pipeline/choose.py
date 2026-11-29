"""予想タイプの設定選び（競馬）。選定期間（テスト年より前でオッズのある年）の成績だけで決め、テスト年は確認のみ。"""
import os, pickle, json, itertools
import numpy as np
import strategy as S

SCRATCH = os.environ.get("HORSE_SCRATCH", "/tmp")
# 朝モデル（成績のみ）と直前モデル（オッズ・馬体重込み）の両方で検証し、タイプごとに成績の良い側を採用する
ZS = {}
for variant in ("morning", "live"):
    p = os.path.join(SCRATCH, f"hprep_{variant}.pkl")
    if os.path.exists(p):
        Z = pickle.load(open(p, "rb"))
        ys = sorted(set(Z["years"]))
        Z["te"], Z["sel"] = Z["years"] == ys[-1], (Z["years"] >= Z["first_odds_year"]) & (Z["years"] < ys[-1])
        Z["pmax"], Z["nrun"] = Z["win"].max(1), Z["mask"].sum(1)
        ZS[variant] = Z
        print(variant, "selection years", sorted(set(Z["years"][Z["sel"]])), Z["sel"].sum(), "| test", ys[-1], Z["te"].sum())


def G(base, **grid):
    return [dict(base, **dict(zip(grid, vals))) for vals in itertools.product(*grid.values())]


def ev(Z, m, st):
    idx, P = Z["cand"][st["kind"]]
    O = Z["odds"][st["kind"]]
    hr, hp, hy = Z["hits"][st["kind"]]
    w = m[hr]
    new = np.cumsum(m) - 1
    return S.evaluate(P[m], O[m], st, Z["pmax"][m], Z["nrun"][m], (new[hr[w]], hp[w], hy[w]))


META = {  # id: (名前, 予想師, ひとこと, 説明, 狙い)
    "gensen": ("厳選", "見送り名人", "ほとんどのレースを見送り、条件がそろったときだけ1点で勝負",
               "来る確率が高く、配当も見合う馬の複勝だけを1点で", "3着以内に来る確率が高く、しかも配当が見合う馬が見つかったレースだけ、複勝1点で勝負する"),
    "fuku": ("的中率重視", "アテル名人", "複勝でとにかく当てにいく", "3着以内に来る確率が最も高い馬の複勝。的中率を最優先",
             "的中率を最優先し、3着以内に来る確率が高い馬の複勝を買う。極端に配当の低い馬だけ外す"),
    "tan": ("単勝", "オッズ職人", "実際の単勝オッズを見て、売れていない割に勝てる馬を拾う", "AIの勝率に比べて単勝オッズが高い馬を狙う",
            "実際の単勝オッズがAIの勝率に比べて高すぎる（＝売れていない）馬を探し、期待値の高い順に買う"),
    "wide": ("ワイド", "カタメ先生", "2頭とも3着以内ならOK。当たりやすさと配当の中間", "2頭が3着以内に入る組み合わせを少点数で",
             "選んだ2頭がどちらも3着以内に入れば当たり。当たりやすいので少ない点数に絞る"),
    "umaren": ("馬連", "バランス博士", "1・2着の2頭を当てる王道", "1・2着に入る2頭の組み合わせ",
               "1着と2着に入る2頭を順不同で当てる。確率と配当の釣り合いが良い組み合わせを選ぶ"),
    "trio": ("3連複", "中穴ハンター", "3着以内の3頭を当てて中〜高配当を狙う", "3着以内に入る3頭の組み合わせを多めの点数で",
             "3着以内に入る3頭を順不同で当てる。1点ずつは当たりにくいので、点数を多めにして中〜高配当を狙う"),
    "tierce": ("3連単", "万馬券ドリーマー", "1・2・3着を着順どおりに。当たれば大きい", "着順どおりの3頭。多くの点数で万馬券を狙う",
               "1・2・3着を着順どおりに当てる。めったに当たらないので点数を多くし、当たれば万馬券という買い方"),
    "ana": ("穴狙い", "穴党キャプテン", "人気薄の一発を単勝で狙う", "単勝15倍以上の人気薄で、AIが人気以上に評価する馬",
            "単勝15倍以上の人気薄のうち、AIの勝率がオッズの割に高い馬を単勝で狙う。当たりにくいが配当は大きい"),
}
A_ = dict()
TYPES = [
    ("gensen", 0.04, G(dict(kind="place", n=1), pmin=[.3, .4, .5, .6], ev=[1.0, 1.05, 1.1, 1.2]), "roi"),
    ("fuku", 0.30, G(dict(kind="place"), n=[1, 2], pmin=[.4, .5, .6], ev=[.75, .8, .85, .9]), "hit"),
    ("tan", 0.20, G(dict(kind="win", by="ev"), n=[1, 2], pmin=[.05, .08, .1, .15, .2], ev=[1.0, 1.1, 1.2, 1.3]), "roi"),
    ("wide", 0.12, G(dict(kind="wide", n=2, fev=.8), pmin=[.1, .15, .2], ev=[.85, .9, 1.0], fill=[2, 3], fpmin=[.05, .1]), "roi"),
    ("umaren", 0.12, G(dict(kind="umaren", n=2), pmin=[.03, .05, .08], ev=[.9, 1.0], fill=[4, 5], fev=[.8, .9], fpmin=[.02, .03]), "roi"),
    ("trio", 0.12, G(dict(kind="trio", n=3), pmin=[.02, .04], ev=[.9, 1.0, 1.1], fill=[5, 7], fev=[.8, .9], fpmin=[.01, .02]), "roi"),
    ("tierce", 0.08, G(dict(kind="tierce", n=3), pmin=[.003, .005, .01], ev=[1.0, 1.2], fill=[10, 15], fev=[.8, 1.0], fpmin=[.002, .003]), "roi"),
    ("ana", 0.05, G(dict(kind="win", by="ev", omin=15), n=[1, 2, 3], pmin=[.02, .03, .04, .05], ev=[1.0, 1.1, 1.2, 1.5]), "roi"),
]
out = []
for sid, share, cands, goal in TYPES:
    best = None
    for variant, Z in ZS.items():
        ysel = Z["years"][Z["sel"]]
        for c0 in cands:
            r, cost, ret = ev(Z, Z["sel"], c0)
            if r["races"] / Z["sel"].sum() < share:
                continue
            yr = [ret[ysel == y].sum() / max(cost[ysel == y].sum(), 1) for y in sorted(set(ysel))]
            if goal == "hit":
                if r["roi"] < 0.84:
                    continue
                r["score"] = r["hit_rate"]
            else:
                r["score"] = r["roi"] - 0.5 * float(np.std(yr))
            if best is None or r["score"] > best[1]["score"]:
                best = (dict(c0, src=variant), r, yr)
    if best is None:
        print(sid, "no candidate")
        continue
    c0, r, yr = best
    Z = ZS[c0["src"]]
    t = ev(Z, Z["te"], c0)[0]
    print(f"{sid:7s} [{c0['src']:7s}] SEL R={r['races']:6d}({r['races'] / Z['sel'].sum():.2f}) pts={r['bets'] / r['races']:.1f} hit={r['hit_rate']:.3f} roi={r['roi']:.3f} [" + " ".join(f"{x:.2f}" for x in yr)
          + f"] | TEST R={t['races']:5d} hit={t['hit_rate']:.3f} avg={t['avg_pay']:.0f} roi={t['roi']:.3f}  # " + " ".join(f"{k}={x}" for k, x in c0.items() if k != "src"), flush=True)
    m = META[sid]
    out.append(dict(c0, id=sid, name=m[0], who=m[1], tagline=m[2], desc=m[3], aim=m[4]))
json.dump(out, open(os.path.join(SCRATCH, "hstrategies.json"), "w"), ensure_ascii=False, indent=1)
