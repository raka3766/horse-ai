"""週次の再学習: 最新の結果まで含めた全データで、朝モデルと直前モデル（単勝オッズ込み）を学習し直す。
  ラウンド数・温度・配当推定モデル・買い目の設定は、検証で決めた値（models/config.json）をそのまま使う。
  usage: python retrain.py
"""
import os, json
import numpy as np
import features, dataset, model as M, publish as PB
from train import attach_odds

par = dict(num_threads=int(os.environ.get("HORSE_THREADS", 4)))
cfg = json.load(open(os.path.join(PB.MODELS, "config.json")))
D, feats = features.build()
assert feats == cfg["feats"], "特徴量の定義がモデルと一致しません"


def fit(D, feats, rounds, use=None):
    RT = dataset.race_table(D)
    vr = RT["T"].valid.values if use is None else RT["T"].valid.values & use(D)
    rows = vr[RT["ridx"]]
    new = np.cumsum(vr) - 1
    m = M.train(D[feats].values.astype(np.float32)[rows], RT["top3"][vr], RT["mask"][vr], new[RT["ridx"][rows]], RT["slot"][rows],
                feats=feats, rounds=rounds, params=par)
    return m, RT["T"].date.values[vr], int(vr.sum())


# 朝モデル
m, d, n = fit(D, feats, cfg["rounds"])
tmp = {"model.txt": m}
tag, n_races = "v" + str(d.max()).replace("-", ""), n
print("morning", tag, n, flush=True)

# 直前モデル（確定単勝オッズがそろっているレースだけで学習。train.py / finalize.py と同じ）
if "feats_live" in cfg:
    Do = attach_odds(D)
    assert cfg["feats_live"] == feats + features.LIVE, "直前モデルの特徴量の定義が一致しません"
    has = lambda X: X.groupby("race_id", sort=False)["odds"].apply(lambda x: x.notna().all()).values
    ml, dl, nl = fit(Do, cfg["feats_live"], cfg["rounds_live"], use=has)
    tmp["model_live.txt"] = ml
    print("live", dl.max(), nl, flush=True)

# 両方そろってから保存する（途中で失敗したら前のモデルのまま）
for name, mm in tmp.items():
    mm.save_model(os.path.join(PB.MODELS, name))
cfg.update(model_tag=tag, train_races=n_races, retrained_on=PB.now_jst().strftime("%Y-%m-%d"))
json.dump(cfg, open(os.path.join(PB.MODELS, "config.json"), "w"), ensure_ascii=False)

# 画面の「モデル更新日」と学習期間の表示も合わせる
sp = os.path.join(PB.OUT, "stats.json")
if os.path.exists(sp):
    stats = json.load(open(sp))
    stats["updated"] = str(d.max())
    if isinstance(stats.get("model"), dict):
        stats["model"].update(train_to=str(d.max()), train_races=n_races)
    PB.dump(stats, sp)
print("retrained", tag, n_races)
