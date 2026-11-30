# Gymnasium 検証（Stable-Baselines3）

Gymnasium の 4 環境で、典型的な 5 手法を学習・評価・比較する単発の検証。
ハイパーパラメータは [rl-baselines3-zoo](https://github.com/DLR-RM/rl-baselines3-zoo) の調整済みの値を使う。

## 使い方

リポジトリのルートから `run.sh` を使う。SB3・sb3-contrib・動画・box2d などはプロジェクトの依存に入れず、
実行時に `uv run --with` で読み込む。

```bash
example/gymnasium/run.sh train ppo cartpole 0        # 1 本学習（手法 環境 seed）
example/gymnasium/run.sh train dqn acrobot 1 --no-video --total-timesteps 20000
example/gymnasium/run.sh all                         # 全手法 × 全環境 × seed 0-2（6 並列、約 30 分）
example/gymnasium/run.sh report                      # runs/<env>/report.html を作成
example/gymnasium/run.sh plot lunarlander            # runs/<env>/curves.png
example/gymnasium/run.sh random mountaincar          # ランダム方策の基準値
```

- 手法: `ppo` `a2c` `trpo`（方策勾配） / `dqn` `qrdqn`（価値ベース）
- 環境: `cartpole` `acrobot` `mountaincar` `lunarlander`
- 同じ手法・環境・seed で学習し直すと、前回の出力は消える

## 構成

```
example/gymnasium/
├── run.sh               実行の入口（uv の --with をまとめる）
├── envs.py              環境ごとの定義：成功/失敗の判定、挙動の指標、レポート用の情報
├── algos/               手法ごとの rl-zoo3 ハイパーパラメータ表（ppo / a2c / trpo / dqn / qrdqn）
├── lib/
│   ├── common.py        評価（固定 seed 10000〜 の貪欲方策、動画、価値予測の記録）
│   └── sb3_eval.py      SB3 の学習ループと評価コールバック
├── tools/
│   ├── report.py        HTML レポートの生成（report_template.html に埋め込む）
│   ├── plot.py          matplotlib の学習曲線
│   └── random_policy.py ランダム方策
└── runs/                出力（gitignore 済み）
    └── <env>/<algo>/seed<k>/  config.json, metrics.jsonl, eval/step<N>.json, videos/
```

## 評価の仕組み

- 学習中、総ステップの 1/20 ごとに、固定 seed の 10 エピソードを貪欲方策で評価する
- 1 本目のエピソードは動画として保存し、価値関数の予測 V(sₜ) と実際の割引リターン Gₜ も記録する
- エピソードの終わり方は環境ごとに 3 種類に分類する（1 つ目が成功）

| 環境 | 成功 | 失敗 1 | 失敗 2 | 解決ライン |
|---|---|---|---|---|
| CartPole | 500 ステップ到達 | カート逸脱 | ポール転倒 | 475 |
| Acrobot | 100 ステップ以内に振り上げ | 遅く振り上げ | 時間切れ | −100 |
| MountainCar | 110 ステップ以内に登頂 | 遅く登頂 | 時間切れ | −110 |
| LunarLander | 着陸して静止 | 墜落・画面外 | 時間切れ | 200 |

レポートでは seed をまとめて集計し、成功が 90% 以上の評価時点を「安定」とする。

## 結果（3 seed の最終評価の平均報酬）

| 手法 | CartPole | Acrobot | MountainCar | LunarLander |
|---|---|---|---|---|
| PPO | **500** | **−82** | −117 | **244** |
| A2C | **500** | **−81** | −113 | 83 |
| TRPO | 459 | **−81** | **−106** | −41 |
| DQN | 286 | **−75** | −122 | 164 |
| QR-DQN | 456 | **−73** | −132 | 123 |

太字は解決ラインを超えたもの。CPU（12 コア、6 並列）で全 60 本、約 30 分。
