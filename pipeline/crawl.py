"""過去の成績ページを取得して data/raw/ses/ に保存する。
usage: python crawl.py 2014-01 2026-11
"""
import sys, os, re, time
from concurrent.futures import ThreadPoolExecutor
import jra


def day_pages(ym, params, cur):
    kind = "pw01skl00" if ym >= cur else "pw01skl10"
    page = jra.post("/JRADB/accessS.html", f"{kind}{ym}/{params[ym]}")
    if not page:
        return []
    return [c for c in jra.actions(page, "pw01srl[01]0") if c[17:23] == ym or c[-11:-5] == ym]


def fetch_day(srl):
    key = srl.split("/")[0][9:]          # 場(2)年(4)回(2)日(2)年月日(8)
    if jra.load_raw("ses", key):
        return "skip"
    page = jra.post("/JRADB/accessS.html", jra.ses_from_srl(srl))
    if not page or "race_result_unit" not in page:
        # +9 の規則が外れた場合はレース選択ページからリンクをたどる
        sel = jra.post("/JRADB/accessS.html", srl)
        ses = jra.actions(sel or "", "pw01ses[01]0")
        ses = [c for c in ses if c.split("/")[0][9:] == key]
        page = jra.post("/JRADB/accessS.html", ses[0]) if ses else None
        if not page or "race_result_unit" not in page:
            return "none"
    jra.save_raw("ses", key, page)
    return "ok"


def main(a, b):
    params, cur = jra.month_params()
    months = [m for m in sorted(params) if a.replace("-", "") <= m <= b.replace("-", "")]
    cnt = {}
    for ym in reversed(months):
        days = day_pages(ym, params, cur)
        with ThreadPoolExecutor(16) as ex:
            for r in ex.map(fetch_day, days):
                cnt[r] = cnt.get(r, 0) + 1
        print(ym, len(days), cnt, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
