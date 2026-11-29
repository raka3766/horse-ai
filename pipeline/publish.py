"""予想JSONの生成（AI評価・買い目・理由コメント）、結果による採点、成績集計（競馬）。"""
import os, json, glob, datetime as dt
import numpy as np
import lightgbm as lgb
import model as M, strategy as S, jra
from parse import VENUES

ROOT = jra.ROOT
OUT = os.path.join(ROOT, "docs", "data")
MODELS = os.path.join(ROOT, "models")
CONF = [("S", 0.45), ("A", 0.33), ("B", 0.24), ("C", 0.0)]      # 本命馬の1着確率
JST = dt.timezone(dt.timedelta(hours=9))
FILL_KEYS = ("fill", "fev", "fpmin")


def now_jst():
    return dt.datetime.now(JST)


def conf_rank(p):
    for r, th in CONF:
        if p >= th:
            return r


def load_models():
    cfg = json.load(open(os.path.join(MODELS, "config.json")))
    booster = lgb.Booster(model_file=os.path.join(MODELS, "model.txt"))
    pay = {k: lgb.Booster(model_file=os.path.join(MODELS, f"payout_{k}.txt")) for k in S.KS
           if os.path.exists(os.path.join(MODELS, f"payout_{k}.txt"))}
    return booster, pay, cfg


def load_live(cfg):
    """直前モデル（単勝オッズ・馬体重・馬場込み）一式。無ければ None"""
    path = os.path.join(MODELS, "model_live.txt")
    if not os.path.exists(path) or "feats_live" not in cfg:
        return None
    pay = {k: lgb.Booster(model_file=os.path.join(MODELS, f"payout_live_{k}.txt")) for k in S.KS
           if os.path.exists(os.path.join(MODELS, f"payout_live_{k}.txt"))}
    return dict(booster=lgb.Booster(model_file=path), feats=cfg["feats_live"], temps=cfg["temps_live"], pay=pay)


def combo_str(kind, horses, nums):
    """枠index の組 → 馬番の文字列（3連単は着順どおり、他は馬番の小さい順）"""
    ns = [int(nums[h]) for h in horses]
    if kind not in S.ORDERED:
        ns = sorted(ns)
    return "-".join(str(x) for x in ns)


# ---------------- コメント ----------------
def horse_note(h, field):
    good, bad = [], []
    sp = [x["sp"] for x in field if x["sp"] is not None]
    if h["sp"] is not None and sp:
        rk = sorted(sp, reverse=True).index(h["sp"]) + 1
        if rk == 1:
            good.append("近走のスピード指数がメンバー1位")
        elif rk <= 3:
            good.append(f"近走のスピード指数がメンバー{rk}位")
        elif rk >= len(sp) - 1 and len(sp) >= 6:
            bad.append("近走のスピード指数は下位")
    if h["top3r"] is not None and h["runs"] >= 3:
        if h["top3r"] >= 0.45:
            good.append(f"3着内率{h['top3r'] * 100:.0f}%と安定")
        elif h["top3r"] <= 0.1:
            bad.append(f"3着内率{h['top3r'] * 100:.0f}%")
    if h["l3"] is not None and h["l3"] <= 0.3:
        good.append("上がり3ハロンが毎回上位")
    if h["jt3"] is not None:
        if h["jt3"] >= 0.33:
            good.append(f"騎手の3着内率{h['jt3'] * 100:.0f}%")
        elif h["jt3"] <= 0.12:
            bad.append(f"騎手の3着内率{h['jt3'] * 100:.0f}%")
    if h["days"] is not None:
        if h["days"] >= 180:
            bad.append(f"{h['days'] // 30}か月ぶりの休み明け")
        elif h["days"] <= 14:
            bad.append("間隔が詰まっている")
    if h["cls_up"] is not None and h["cls_up"] >= 0.35:
        bad.append("前走より相手が強くなる")
    elif h["cls_up"] is not None and h["cls_up"] <= -0.35:
        good.append("前走より相手が楽になる")
    if h["dist_n"] == 0 and h["runs"] >= 2:
        bad.append("この距離帯は初めて")
    if h["runs"] == 0:
        bad.append("初出走で過去の成績がない")
    return good, bad


def race_comment(race, horses, win, top3, mkt, win0=None):
    """戻り値: (一行要約, [(見出し, 本文), ...])"""
    order = [int(x) for x in np.argsort(-win)]
    f, r2, r3 = order[0], order[1], order[2]
    nm = lambda k: f"{horses[k]['num']}番{horses[k]['name']}"
    pm = float(win[f])
    good, bad = horse_note(horses[f], horses)
    s1 = f"{nm(f)}（{horses[f]['jockey']}）。1着確率{pm * 100:.0f}%、3着以内{float(top3[f]) * 100:.0f}%。"
    s1 += ("根拠は" + "、".join(good[:4]) + "。") if good else "突出した材料はないが、総合力で最上位の評価。"
    if bad:
        s1 += "不安材料は" + "、".join(bad[:2]) + "。"
    parts = [("本命", s1)]
    s2 = ""
    for k in (r2, r3):
        g, w = horse_note(horses[k], horses)
        s2 += f"{nm(k)}は1着{float(win[k]) * 100:.0f}%・3着以内{float(top3[k]) * 100:.0f}%" + ("。" + "、".join(g[:2]) if g else "") + ("。ただし" + w[0] if w else "") + "。"
    parts.append(("相手", s2))
    if mkt is not None:
        w0 = win if win0 is None else win0       # 妙味は「成績だけで見たAI評価」と人気の比較
        gap = [(float(w0[k] / max(mkt[k], 1e-6)), k) for k in range(len(horses)) if w0[k] >= 0.06]
        up = sorted(gap, reverse=True)[:2]
        dn = sorted(gap)[:1]
        s3 = "成績だけで見たAIの評価が人気を上回るのは" + "、".join(f"{nm(k)}（成績からの評価 {float(w0[k]) * 100:.0f}%・人気からの計算 {float(mkt[k]) * 100:.0f}%・単勝{horses[k]['odds']:.1f}倍）" for g, k in up if g > 1.15)
        if "（" in s3:
            parts.append(("妙味", s3 + "。売れている割に来る確率が高いと見る馬。"))
        fm = int(np.argmax(mkt))
        if dn and dn[0][0] < 0.75:
            k = dn[0][1]
            parts.append(("過剰人気", f"{nm(k)}は単勝{horses[k]['odds']:.1f}倍と売れているが、成績から見た1着確率は{float(w0[k]) * 100:.0f}%で、オッズほどの裏付けはないと見る。"))
        if fm != f:
            parts.append(("人気", f"1番人気は{nm(fm)}（単勝{horses[fm]['odds']:.1f}倍）で、AIの本命とは異なる。"))
    n = len(horses)
    deb = sum(1 for h in horses if h["runs"] == 0)
    warn = []
    if deb >= max(2, n // 3):
        warn.append(f"{n}頭中{deb}頭が初出走で、過去の成績からは力関係を測りにくい")
    if n >= 16:
        warn.append(f"{n}頭立ての多頭数で紛れやすい")
    if warn:
        parts.append(("注意点", "。".join(warn) + "。"))
    if pm >= 0.45:
        v, short = "本命の信頼度が高い。相手を絞って勝負できる。", "堅い"
    elif pm >= 0.33:
        v, short = "本命サイド優勢。相手は手広く。", "本命優勢"
    elif pm >= 0.24:
        v, short = "上位は拮抗。本命から入るなら複勝やワイドが無難。", "やや混戦"
    else:
        v, short = "混戦で波乱含み。見送りか、少額で手広く。", "混戦"
    parts.append(("結論", v))
    return f"本命{horses[f]['num']}番{horses[f]['name']} {pm * 100:.0f}%・相手{horses[r2]['num']}番・{short}", parts


def zone_text(st):
    od = "実オッズ" if st["kind"] == "win" else "推定オッズ"
    parts = []
    if "omin" in st and st.get("omax", 1e9) < 1e8:
        parts.append(f"{od}{st['omin']:g}〜{st['omax']:g}倍")
    elif "omin" in st:
        parts.append(f"{od}{st['omin']:g}倍以上")
    if st.get("pmin"):
        parts.append(f"AI確率{st['pmin'] * 100:g}%以上")
    if "ev" in st:
        parts.append(f"期待値{st['ev']:.2f}以上")
    if st.get("pmax", (0, 1))[0] > 0:
        parts.append(f"本命馬の1着確率{st['pmax'][0] * 100:g}%以上のレース")
    return "・".join(parts) or "確率の高い順"


def pick_comment(st, picks, near=None, odds_at=None):
    zone = zone_text(st)
    od = "実オッズ" if st["kind"] == "win" else "推定オッズ"
    aim = st.get("aim", "")
    need = st.get("fill") or st.get("min_pts") or 1
    if not picks:
        no_core = near is None or ("ev" in st and near[1] * near[2] < st["ev"]) or (st.get("pmin") and near[1] < st["pmin"])
        why = "基準を満たす買い目がない" if no_core or need == 1 else f"基準を満たす買い目はあるが{need}点そろわない"
        d = (aim + "。" if aim else "") + f"このタイプの基準は「{zone}」" + (f"で、1レース{need}点以上そろえて買う" if need > 1 else "") + "。"
        if near:
            d += f"このレースで最も基準に近い買い目は{near[0]}（AI確率{near[1] * 100:.1f}%・{od}{near[2]:.1f}倍・期待値{near[1] * near[2]:.2f}）。{why}ため見送り。"
        d += "無理に買うと長期の回収率が下がるため、買わないのもこのタイプの予想のうち。"
        return dict(s=f"見送り：{why}（基準：{zone}）。", d=d)
    core = [x for x in picks if x.get("m", 1)] or picks
    sub = [x for x in picks if not x.get("m", 1)]
    one = lambda x: f"{x['c']}（確率{x['p'] * 100:.1f}%・{x['o']:.1f}倍・期待値{x['p'] * x['o']:.2f}）"
    multi = st["kind"] in ("place", "wide")       # 複数同時に当たりうる券種
    tot = min(sum(x["p"] for x in picks), 0.99) if not multi else 1 - np.prod([1 - x["p"] for x in picks])
    exp = sum(x["p"] * x["o"] for x in picks) / len(picks)
    lo, hi = min(x["o"] for x in picks), max(x["o"] for x in picks)
    t = core[0]
    s = f"本線{t['c']}は確率{t['p'] * 100:.1f}%・{t['o']:.1f}倍（期待値{t['p'] * t['o']:.2f}）。計{len(picks)}点で的中見込み{tot * 100:.0f}%。"
    d = (aim + "。" if aim else "") + f"本線の基準は「{zone}」。本線は" + "、".join(one(x) for x in core[:5]) + (f"、ほか{len(core) - 5}点" if len(core) > 5 else "") + "。"
    if sub:
        d += "押さえは同じ狙いの範囲から" + ("期待値" if st.get("by") == "ev" else "確率") + "の高い順に" + "、".join(one(x) for x in sub[:5]) + (f"、ほか{len(sub) - 5}点" if len(sub) > 5 else "") + "。"
    d += f"合計{len(picks)}点で、どれかが当たる確率は約{tot * 100:.0f}%。当たれば100円あたり{lo * 100:,.0f}〜{hi * 100:,.0f}円の払戻（{od}）。均等に買った場合の期待回収率は約{exp * 100:.0f}%。"
    d += (f"単勝オッズは{odds_at}時点のもので、締切までに変わります。" if odds_at and odds_at != "確定" else "確定オッズで再現した買い目。" if odds_at == "確定" else "")
    if st["kind"] != "win":
        d += "この券種のオッズは、単勝オッズと過去の払戻から推定した値です。購入前に実際のオッズを確認してください。"
    return dict(s=s, d=d)


# ---------------- 予想JSON ----------------
def core_of(st):
    return {k: v for k, v in st.items() if k not in FILL_KEYS}


def make_picks(st, idx, P, O, pmax, n_run, nums):
    """1レースぶん（idx,P,O は (K,)）の買い目リストと、見送り時の最も近い買い目"""
    P2, O2 = P[None, :], O[None, :]
    mask = S.tickets(P2, O2, st, np.array([pmax]), np.array([n_run]))[0]
    core = S.tickets(P2, O2, core_of(st), np.array([pmax]), np.array([n_run]))[0]
    sel = np.flatnonzero(mask)
    key = (P[sel] * O[sel] if st.get("by") == "ev" else P[sel]) + 1e6 * core[sel]
    sel = sel[np.argsort(-key)]
    hz = M.COMBOS[st["kind"]]
    picks = [dict(c=combo_str(st["kind"], hz[idx[j]], nums), p=round(float(P[j]), 4), o=round(float(O[j]), 1), m=int(core[j])) for j in sel]
    ok = (P >= st.get("pmin", 0)) & (P > 0) & (O >= st.get("omin", 0)) & (O < st.get("omax", 1e12))
    near = None
    if ok.any():
        j = int(np.argmax(np.where(ok, P * O, -1)))
        near = (combo_str(st["kind"], hz[idx[j]], nums), float(P[j]), float(O[j]))
    return picks, near


def apply_result(race, kinds, payouts, order, scratched=()):
    """payouts: {kind: [(馬番の組 "1-2", 円)]}。order: 着順どおりの馬番（上位3頭）。買い目は変えず結果だけ書く。"""
    res = dict(order=order, pay={k: [[c, y] for c, y in v] for k, v in payouts.items()}, hits={}, cost={})
    for sid, picks in race.get("picks", {}).items():
        kind = kinds.get(sid)
        if not kind or not picks:
            continue
        live = [p["c"] for p in picks if not any(int(x) in scratched for x in p["c"].split("-"))]
        res["cost"][sid] = len(live)
        won = [(c, y) for c, y in payouts.get(kind, []) if c in live]
        if won:
            res["hits"][sid] = dict(combo=[c for c, _ in won], pay=int(sum(y for _, y in won)))
    race["result"] = res


def day_row(day, sids):
    rows = {sid: [0, 0, 0, 0] for sid in sids}
    got = 0
    for v in day["venues"]:
        for r in v["races"]:
            res = r.get("result")
            if not res:
                continue
            got += 1
            for sid, c in res["cost"].items():
                if sid in rows and c:
                    q = rows[sid]
                    q[0] += 1; q[1] += c
                    if sid in res["hits"]:
                        q[2] += 1; q[3] += res["hits"][sid]["pay"]
    return rows if got else None


def upsert_daily(stats, date, row):
    dl = stats["daily"]
    if date in dl["dates"]:
        i = dl["dates"].index(date)
    else:
        dl["dates"].append(date)
        order = np.argsort(dl["dates"])
        dl["dates"] = [dl["dates"][k] for k in order]
        for sid in dl["rows"]:
            for k in ("races", "bets", "hits", "ret"):
                a = dl["rows"][sid][k] + [0]
                dl["rows"][sid][k] = [a[j] for j in order]
        i = dl["dates"].index(date)
    for sid, (a, b, c, d) in row.items():
        q = dl["rows"].setdefault(sid, {k: [0] * len(dl["dates"]) for k in ("races", "bets", "hits", "ret")})
        q["races"][i], q["bets"][i], q["hits"][i], q["ret"][i] = a, b, c, d


def write_index():
    ds = sorted((os.path.basename(f)[:10] for f in glob.glob(os.path.join(OUT, "pred", "*.json"))), reverse=True)
    today = now_jst().strftime("%Y-%m-%d")
    past = [d for d in ds if d <= today]
    nxt = sorted(d for d in ds if d >= today)
    json.dump(dict(dates=ds, latest=(nxt[0] if nxt else (past[0] if past else None)), generated_at=now_jst().strftime("%m/%d %H:%M")),
              open(os.path.join(OUT, "index.json"), "w"), ensure_ascii=False)


def dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, "w"), ensure_ascii=False, separators=(",", ":"))
