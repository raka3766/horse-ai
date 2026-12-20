"""JRA成績ページ（1開催日・1競馬場の全レース）と出馬表ページを表形式に変換する。"""
import re, os, glob, gzip, html, json
import pandas as pd
import jra

PARSED = os.path.join(jra.ROOT, "data", "parsed")
VENUES = {"01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京", "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉"}
KINDS = {"win": "単勝", "place": "複勝", "wakuren": "枠連", "wide": "ワイド", "umaren": "馬連", "umatan": "馬単", "trio": "3連複", "tierce": "3連単"}
GZ = {"method": "gzip", "mtime": 0}   # 時刻を埋め込まない（中身が同じなら同じファイルになり、無駄なコミットが出ない）
Z2H = str.maketrans("０１２３４５６７８９", "0123456789")


def _t(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s or ""))).strip()


def _cell(row, cls):
    m = re.search(r'<td class="' + cls + r'"[^>]*>(.*?)</td>', row, flags=re.S)
    return m.group(1) if m else ""


def _num(s, f=float):
    try:
        return f(str(s).replace(",", ""))
    except ValueError:
        return None


def _time(s):
    m = re.match(r"(?:(\d+):)?(\d+)\.(\d)", s.strip())
    return (int(m.group(1) or 0) * 60 + int(m.group(2)) + int(m.group(3)) / 10) if m else None


def _header(block):
    """レース見出し（結果ページ・出馬表ページ共通）"""
    h = {}
    m = re.search(r"発走時刻：\s*<strong>(\d+)時(\d+)分", block)
    h["start"] = f"{int(m.group(1)):02d}:{m.group(2)}" if m else ""
    m = re.search(r'<li class="weather">.*?<span class="txt">(.*?)</span>', block, flags=re.S)
    h["weather"] = _t(m.group(1)) if m else ""
    for cls, key in (("turf", "going_turf"), ("durt", "going_dirt")):
        m = re.search(r'<li class="' + cls + r'">.*?<span class="txt">(.*?)</span>', block, flags=re.S)
        h[key] = _t(m.group(1)) if m else ""
    m = re.search(r'<span class="race_name">(.*?)</h2>', block, flags=re.S)
    name = m.group(1) if m else ""
    g = re.search(r"icon_grade_(\w+?)\.png", name)
    h["grade"] = g.group(1).upper() if g else ""
    h["rname"] = _t(re.sub(r'<span class="grade_icon.*', "", name, flags=re.S))
    for key in ("category", "class", "rule", "weight"):
        m = re.search(r'<div class="cell ' + key + r'">(.*?)</div>', block, flags=re.S)
        h["wrule" if key == "weight" else key] = _t(m.group(1)) if m else ""
    m = re.search(r'<div class="cell course">(.*?)</div>', block, flags=re.S)
    c = _t(m.group(1)) if m else ""
    d = re.search(r"([\d,]+)\s*メートル", c)
    h["dist"] = int(d.group(1).replace(",", "")) if d else None
    h["surface"] = "障害" if "障害" in h["category"] or "障害" in c else ("ダート" if "ダート" in c else "芝")
    h["turn"] = "右" if "右" in c else "左" if "左" in c else "直" if "直" in c else ""
    h["course"] = c
    m = re.search(r'<span class="cap">1着</span><span class="num">([\d,]+)</span>', block)
    h["prize1"] = _num(m.group(1)) if m else None
    return h


def _runner(row):
    hm = re.search(r"CNAME=pw01dud[01]0(\d{10})/", row)
    jm = re.search(r"pw04kmk00(\d+)/", _cell(row, "jockey"))
    tm = re.search(r"pw05cmk00(\d+)/", _cell(row, "trainer"))
    wk = re.search(r'alt="枠(\d)', _cell(row, "waku"))
    age = _t(_cell(row, "age"))
    jk = _cell(row, "jockey")
    mark = re.search(r'class="mark jockey">(.*?)</span>', jk)
    hw = _cell(row, "h_weight")
    w = re.match(r"\s*(\d+)", _t(hw))
    dw = re.search(r"\(([+-]?\d+)\)", hw)
    return dict(frame=int(wk.group(1)) if wk else None, num=_num(_t(_cell(row, "num")), int),
                horse_id=hm.group(1) if hm else "", horse=_t(_cell(row, "horse")),
                sex=age[:-1] if age else "", age=_num(age[-1:], int) if age else None,
                carried=_num(_t(_cell(row, "weight")).replace("kg", "").strip()),
                jockey_id=jm.group(1) if jm else "", jockey=_t(re.sub(r'<span[^>]*class="mark jockey">.*?</span>', "", jk)),
                jmark=_t(mark.group(1)) if mark else "",
                bw=int(w.group(1)) if w else None, bw_diff=int(dw.group(1)) if dw else None,
                trainer_id=tm.group(1) if tm else "", trainer=_t(_cell(row, "trainer")))


def parse_ses(page, key):
    """成績ページ → (races, runners, payouts) のリスト。key=場(2)年(4)回(2)日(2)年月日(8)"""
    venue, year, kai, day, ymd = key[:2], key[2:6], key[6:8], key[8:10], key[10:18]
    date = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"
    races, runners, pays = [], [], []
    for blk in re.split(r'<div class="race_result_unit" id="race_result_', page)[1:]:
        rno = int(re.match(r"(\d+)R", blk).group(1))
        rid = f"{ymd}{venue}{rno:02d}"
        tb = re.search(r"<tbody>(.*?)</tbody>", blk, flags=re.S)
        if not tb:
            continue
        h = _header(blk)
        om = re.search(r"(pw151ou[01]0[0-9A-Za-z]+/[0-9A-F]{2})", blk)
        lap = re.search(r"上り\s*4F\s*([\d.]+)\s*-\s*3F\s*([\d.]+)", _t(blk))
        rows = re.findall(r"<tr>(.*?)</tr>", tb.group(1), flags=re.S)
        n = 0
        for row in rows:
            r = _runner(row)
            if r["num"] is None:
                continue
            pl = _t(_cell(row, "place")).translate(Z2H)
            corners = [x.translate(Z2H) for x in re.findall(r"<li[^>]*>\s*([^<\s]+)\s*</li>", _cell(row, "corner"))]
            r.update(race_id=rid, place=int(pl) if pl.isdigit() else 0, status="" if pl.isdigit() else pl,
                     time=_time(_t(_cell(row, "time"))), margin=_t(_cell(row, "margin")),
                     c_first=_num(corners[0], int) if corners else None, c_last=_num(corners[-1], int) if corners else None,
                     last3f=_num(_t(_cell(row, "f_time"))), pop=_num(_t(_cell(row, "pop")), int))
            runners.append(r)
            n += 1
        races.append(dict(race_id=rid, date=date, venue=venue, year=int(year), kai=int(kai), day=int(day), rno=rno, n=n,
                          odds_cname=om.group(1) if om else "", race_l4f=_num(lap.group(1)) if lap else None,
                          race_l3f=_num(lap.group(2)) if lap else None, **h))
        for cls in KINDS:
            m = re.search(r'<li class="' + cls + r'"[^>]*>(.*?)</li>', blk, flags=re.S)   # 2026-12 に属性(aria-*)が追加されたので属性つきも許す
            if not m:
                continue
            for num, yen, pop in re.findall(r'<div class="num"[^>]*>(.*?)</div>\s*<div class="yen"[^>]*>([\d,]+)<span class="unit">円</span></div>\s*(?:<div class="pop"[^>]*>(\d+))?', m.group(1), flags=re.S):
                pays.append(dict(race_id=rid, kind=cls, combo=_t(num), yen=int(yen.replace(",", "")), pop=_num(pop or "", int)))
    return races, runners, pays


def parse_des(page, key):
    """出馬表ページ（全レース表示）→ (races, runners)。当日は馬体重と単勝オッズも入る。"""
    venue, year, kai, day, ymd = key[:2], key[2:6], key[6:8], key[8:10], key[10:18]
    date = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"
    races, runners = [], []
    for blk in re.split(r'id="syutsuba_', page)[1:]:
        m = re.match(r"(\d+)R", blk or "")
        tb = re.search(r"<tbody>(.*?)</tbody>", blk or "", flags=re.S)
        if not m or not tb:
            continue
        rno = int(m.group(1))
        rid = f"{ymd}{venue}{rno:02d}"
        h = _header(blk)
        n = 0
        for row in re.findall(r"<tr>(.*?)</tr>", tb.group(1), flags=re.S):
            r = _runner(row)
            if r["num"] is None:
                continue
            od = _t(_cell(row, "odds"))
            r.update(race_id=rid, odds=_num(od) if re.match(r"^[\d.]+$", od) else None, scratched=int("取消" in row or "除外" in row))
            runners.append(r)
            n += 1
        races.append(dict(race_id=rid, date=date, venue=venue, year=int(year), kai=int(kai), day=int(day), rno=rno, n=n, **h))
    return races, runners


def build(years=None):
    """raw/ses → data/parsed/{races,runners,payouts}_YYYY.csv.gz"""
    os.makedirs(PARSED, exist_ok=True)
    files = sorted(glob.glob(os.path.join(jra.RAW, "ses", "*.html.gz")))
    by = {}
    for f in files:
        by.setdefault(os.path.basename(f)[10:14], []).append(f)
    for y, fs in sorted(by.items()):
        if years and y not in years:
            continue
        R, U, P = [], [], []
        for f in fs:
            a, b, c = parse_ses(gzip.open(f, "rt", encoding="utf-8").read(), os.path.basename(f)[:18])
            R += a; U += b; P += c
        for name, rows in (("races", R), ("runners", U), ("payouts", P)):
            pd.DataFrame(rows).to_csv(os.path.join(PARSED, f"{name}_{y}.csv.gz"), index=False, compression=GZ)
        print(y, len(R), len(U), len(P), flush=True)


def update(keys):
    """指定した成績ページ（raw/ses のキー）だけ解析し直して、年別CSVの該当レースを差し替える"""
    new = {"races": [], "runners": [], "payouts": []}
    for key in keys:
        page = jra.load_raw("ses", key)
        if not page:
            continue
        a, b, c = parse_ses(page, key)
        new["races"] += a; new["runners"] += b; new["payouts"] += c
    dt = {"race_id": str, "horse_id": str, "jockey_id": str, "trainer_id": str, "venue": str, "combo": str, "status": str, "jmark": str}
    for name, rows in new.items():
        if not rows:
            continue
        df = pd.DataFrame(rows)
        for y, part in df.groupby(df["race_id"].str[:4]):
            path = os.path.join(PARSED, f"{name}_{y}.csv.gz")
            if os.path.exists(path):
                old = pd.read_csv(path, dtype=dt)
                part = pd.concat([old[~old["race_id"].isin(set(part["race_id"]))], part], ignore_index=True)
            part.sort_values("race_id", kind="stable").to_csv(path, index=False, compression=GZ)
    return len(new["races"])


def load(name):
    fs = sorted(glob.glob(os.path.join(PARSED, f"{name}_*.csv.gz")))
    dt = {"race_id": str, "horse_id": str, "jockey_id": str, "trainer_id": str, "venue": str, "combo": str, "status": str, "jmark": str}
    return pd.concat([pd.read_csv(f, dtype=dt) for f in fs], ignore_index=True)


if __name__ == "__main__":
    import sys
    build(set(sys.argv[1:]) or None)
