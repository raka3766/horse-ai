"""JRA公式サイトへのアクセス（成績・オッズ・出馬表ページ）。"""
import re, html, time, gzip, os, urllib.request, urllib.parse

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RAW = os.path.join(ROOT, "data", "raw")
TOP = ("/JRADB/accessS.html", "pw01skl00999999/B3")


def post(path, cname, tries=4):
    data = urllib.parse.urlencode({"cname": cname}).encode()
    for k in range(tries):
        try:
            req = urllib.request.Request("https://www.jra.go.jp" + path, data=data, headers={"User-Agent": UA})
            return urllib.request.urlopen(req, timeout=60).read().decode("shift_jis", errors="replace")
        except Exception:
            time.sleep(2 * (k + 1))
    return None


def text(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


def actions(page, prefix):
    """ページ内のリンクから、指定した種類の cname を重複なく取り出す"""
    out = []
    for c in re.findall(r"['\"=](" + prefix + r"[0-9A-Za-z]+/[0-9A-F]{2})", page):
        if c not in out:
            out.append(c)
    return out


def month_params(top=None):
    """{'YYYYMM': チェックサム} （過去の成績の月別ページ用）"""
    top = top or post(*TOP)
    out = {}
    for yymm, cs in re.findall(r'objParam\["(\d{4})"\]="([0-9A-F]{2})"', top):
        y = int(yymm[:2])
        out[f"{1900 + y if y >= 80 else 2000 + y}{yymm[2:]}"] = cs
    cur = re.search(r'var yearMonth = "(\d{6})"', top)
    return out, (cur.group(1) if cur else None)


def ses_from_srl(srl):
    """レース選択ページ(srl)の cname から、全レース成績ページ(ses)の cname を作る（チェックサムは +9）"""
    body, cs = srl.split("/")
    return body.replace("srl", "ses", 1) + "/%02X" % ((int(cs, 16) + 9) % 256)


def save_raw(kind, key, page):
    d = os.path.join(RAW, kind)
    os.makedirs(d, exist_ok=True)
    with gzip.open(os.path.join(d, key + ".html.gz"), "wt", encoding="utf-8") as f:
        f.write(page)


def load_raw(kind, key):
    p = os.path.join(RAW, kind, key + ".html.gz")
    return gzip.open(p, "rt", encoding="utf-8").read() if os.path.exists(p) else None
