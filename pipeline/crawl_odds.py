"""過去レースの確定オッズ（単勝・複勝）を取得して data/parsed/odds_YYYY.csv.gz に保存する。
usage: python crawl_odds.py 2022 2026
"""
import sys, os, re
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
import jra, parse


def parse_odds(page):
    """単勝・複勝オッズのページ → [(馬番, 単勝, 複勝下限, 複勝上限)]"""
    tb = re.search(r"<tbody>(.*?)</tbody>", page or "", flags=re.S)
    out = []
    if not tb:
        return out
    for row in re.findall(r"<tr>(.*?)</tr>", tb.group(1), flags=re.S):
        num = re.search(r'<td class="num">\s*(\d+)', row)
        tan = re.search(r'<td class="odds_tan[^"]*">\s*(?:<[^>]+>\s*)*([\d.]+)', row)
        lo = re.search(r'<span class="min">([\d.]+)', row)
        hi = re.search(r'<span class="max">([\d.]+)', row)
        if num and tan:
            out.append((int(num.group(1)), float(tan.group(1)), float(lo.group(1)) if lo else None, float(hi.group(1)) if hi else None))
    return out


def main(y0, y1):
    R = parse.load("races")
    for y in range(int(y1), int(y0) - 1, -1):
        path = os.path.join(parse.PARSED, f"odds_{y}.csv.gz")
        q = R[(R.year == y) & R.odds_cname.fillna("").ne("")]
        done = set()
        rows = []
        if os.path.exists(path):
            old = pd.read_csv(path, dtype={"race_id": str})
            done = set(old.race_id)
            rows = old.values.tolist()
        jobs = [(r, c) for r, c in zip(q.race_id, q.odds_cname) if r not in done]
        if not jobs:
            print(y, "already complete", len(done), flush=True)
            continue

        def fetch(j):
            return j[0], parse_odds(jra.post("/JRADB/accessO.html", j[1]))
        got = 0
        with ThreadPoolExecutor(8) as ex:
            for rid, od in ex.map(fetch, jobs):
                got += bool(od)
                rows += [[rid, *x] for x in od]
        pd.DataFrame(rows, columns=["race_id", "num", "odds", "place_min", "place_max"]).to_csv(path, index=False, compression=parse.GZ)
        print(y, "fetched", got, "/", len(jobs), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
