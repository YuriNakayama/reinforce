# 9位: Boey (CJBoey)

> 出典: [9th Place Solution - End-to-End JAX PPO](https://www.kaggle.com/competitions/orbit-wars/writeups/9th-place-solution-end-to-end-jax-ppo)（Kaggle write-up, 2026-07-20）
> コード: [CJBoey/kaggle-orbit-wars](https://github.com/CJBoey/kaggle-orbit-wars)
> 最終スコア: 1687.1 / 読了日: 2026-11-30

## 概要

環境・観測生成・マスク・rollout・optimizer を **すべて JAX で jit + vmap した end-to-end の PPO** を、GPU 1 枚（RTX 4090 / 5090）で学習。JAX 環境は Kaggle の参照エンジンとステップごとに完全一致するまでパリティテストで検証。2p と 4p は別モデル・別 league で学習。**本 repo の JAX シミュレータ構成に最も近い事例**。

## 観点別

| 観点 | 内容 |
|---|---|
| family | reinforce |
| 状態表現 | 惑星トークン（最大 44）+ 全体トークン。**艦隊は目的地の惑星の特徴に畳み込む**（発射後の艦隊は意思決定を持たないため。観測設計で最も重要とのこと）。プレイヤー視点に回転して席に依らない表現にする。惑星ごとの主な特徴は次の 4 つ。① 何もしない場合に最初に所有が変わる時刻・新しい所有者・その時の艦数。② **Calendar**：向かってくる艦隊を所有者 × ETA 11 バケットで集計。③ **Planet Future**：新たな発射がない場合を 30 行（horizon 48）でターンごとにシミュレーション。④ Fourier 位置エンコーディング。さらに彗星の将来経路（10 オフセット）を Conv1D で読み、到着先の惑星に加算 |
| 行動設計 | 自己回帰の pointer head：発射元（+ 停止トークン）→ 目的地 → 割合（10 段階）を、**1 ターン最大 8 発射**まで繰り返す。GRU で前の選択を後続の head に伝え、ターン内で協調した計画を立てる。同じ惑星からの複数回発射も可。マスクと発射角は同じ固定小数点の迎撃ソルバーで計算し、提出時はエンジンと同じ衝突判定で角度を再計算して、当たらない発射を除外 |
| モデル | Conv1D による時系列エンコーダ 3 種を惑星トークンへの残差として加算 → 自己注意 4 層（4 head、gated FFN）→ GRU 付きの自己回帰 head + value head。2p：embed 256、約 5M（1M から warm start）。4p：embed 128、約 1M + LSTM（truncated BPTT 16） |
| 学習 | PPO + GAE、自己対戦 + population based training。**動的 entropy**（head ごとに目標 entropy を設定し、係数をオンラインで調整）。終盤に lr と目標 entropy を下げて仕上げ |
| 報酬 | 2p：±1。4p：単独勝者 +1、他 3 人 -1 |
| ハイパラ | lr 2.5e-4（2p）/ 5e-5（4p）、並列環境 260 / 220、rollout 400 / 480、epoch 1、minibatch 60、γ 0.9999、λ 0.95、clip 0.2 |
| 学習量 | 2p：1M ベース 約 3.95B + 5M 約 2.4B = 約 6.35B ステップ。4p：約 3.95B ステップ。3K〜9K steps/s |
| 計算資源 | RTX 5090 1 枚 / run |
| 推論 | ほぼ greedy（温度 0.01） |

## 効いた工夫

- JAX への書き直しと厳密なパリティテスト：学習時と本番で物理のズレがない
- 艦隊を惑星ごとの時系列信号に畳み込む（数百の艦隊オブジェクトの代わりに約 44 トークン）
- Calendar と Planet Future の併用：情報は重複するが、どちらか一方より強く、サンプル効率も高い
- 2p モデルを 1M から 5M に拡大（明確に向上）
- 2p は純粋な自己対戦で十分：league を 20% 混ぜても差なし。ローカル評価と LB がよく一致した
- 動的 entropy：強さは同等だが、発射数が少なく決断の速い方策になった
- 4p の LSTM：多少の改善（コストに見合うかは本人も懐疑的）

## 効かなかった / 課題

- **ペア（エッジ）の到達可能性特徴**：学習が不安定になり、効果は中立〜マイナス。ただし本人は、上位勢（Felix M Neumann ら）では大きく効いていたので、自分の実装の問題だろうと述べている
- 4p のローカル評価が信頼できない（2v2 と 1v1v1v1 で判定が食い違う）。固定の多様な評価用相手を用意すべきだった
- 4p のモデル拡大（1M 超）は効果を判別できなかった
- 2p の LSTM は効果なし
- 送る割合の観察：約 95% の発射が全艦

## 本 repo との関連

- `backend/simulate/orbit_wars/jax/`（jit + vmap）と同じ方針。パリティテストの考え方も共通
- 観測設計（艦隊の畳み込み、Calendar、Planet Future）はそのまま参考にできる
