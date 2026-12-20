# 競馬AI予想

JRA中央競馬の全レース（障害を除く）を独自AIで評価し、当日の単勝オッズと比べて買い目を出し、結果が出たら自動で答え合わせをするアプリです。

## 仕組み

```
JRA公式サイト（成績・出馬表・単勝オッズ）
        │  pipeline/jra.py, crawl.py, crawl_odds.py, parse.py
        ▼
data/parsed/*.csv.gz   … 2014年以降の全レース（約4.5万レース・62万出走）と確定オッズ
        │  pipeline/features.py   ← その日より前の成績だけで特徴量を作る
        ▼
着順モデル (pipeline/model.py)
  ・LightGBM を Plackett-Luce 尤度（1〜3着の並び）で学習。出走頭数（5〜18頭）はマスクで扱う
  ・スピード指数（タイムを競馬場・距離・その日の馬場で補正）、着順、上がり、脚質、クラス、間隔、騎手・調教師 など
  ・単勝・複勝・馬連・ワイド・3連複・3連単の確率を計算（オッズは使わない）
        │
直前モデル
  ・上の特徴量に、当日の単勝オッズ・人気・馬体重・馬場状態を加えたモデル（2014年以降の確定オッズで学習）
  ・オッズが発表されたレースは、表示する確率と買い目をこちらで作る
        │
オッズとの比較 (pipeline/strategy.py)
  ・単勝は実オッズ、その他の券種は「単勝オッズ＋過去の払戻」から配当を推定
  ・AI確率×オッズ（期待値）で買い目を選ぶ。設定は複数年のウォークフォワード検証で選定
        ▼
docs/data/pred/YYYY-MM-DD.json → docs/（静的サイト / GitHub Pages）
```

## 自動運用

`.github/workflows/hourly.yml` が1時間ごとに `pipeline/daily.py` を実行します。

1. 直近の成績ページを取り込み、終わったレースを採点
2. 出馬表が出ていればAIの評価を公開
3. 単勝オッズが出ているレースは買い目を表示（発走まで更新、発走後は固定）
4. 毎週月曜3時以降の最初の実行で `pipeline/retrain.py` を実行し、最新の結果まで含めて朝モデル・直前モデルを学習し直す（ラウンド数・温度・配当推定・買い目の設定は検証で決めた値のまま）

## セットアップ

1. Settings → Pages → Source「Deploy from a branch」、Branch `main` / `/docs`
2. Settings → Actions → General → Workflow permissions「Read and write permissions」

## モデルを作り直す

```bash
pip install -r requirements.txt
cd pipeline
python crawl.py 2014-01 2026-11          # 成績ページの取得
python parse.py                          # 表形式に変換
python crawl_odds.py 2014 2026           # 確定オッズ（単勝・複勝）
HORSE_SCRATCH=/tmp python train.py morning 2026-01-01   # ウォークフォワード学習（朝モデル）
HORSE_SCRATCH=/tmp python train.py live 2026-01-01      # ウォークフォワード学習（直前モデル）
HORSE_SCRATCH=/tmp python prep.py morning 2019          # 買い目候補・的中・オッズの準備
HORSE_SCRATCH=/tmp python prep.py live 2019
HORSE_SCRATCH=/tmp python choose.py                     # 予想タイプの設定選び
HORSE_SCRATCH=/tmp python finalize.py                   # 成績集計・本番モデル・予想JSON
```

## 注意

- 予想は的中や利益を保証するものではありません。馬券の控除率は20〜27.5%です。
- 検証は確定オッズで行っています。実際は発走前のオッズで買うため、成績は下振れすることがあります。
- データ出典: JRA（日本中央競馬会）公式サイト。アクセスは1時間に数ページに抑えています。
