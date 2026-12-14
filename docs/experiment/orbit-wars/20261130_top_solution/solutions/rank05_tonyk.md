# 5位: TonyK (tonykozlovsky)

> 出典: [Orbit Wars 5th place solution](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-5th-place-solution)（Kaggle write-up, 2026-07-20）
> コード: [tonykozlovsky/orbit-wars-2026-pub](https://github.com/tonykozlovsky/orbit-wars-2026-pub)
> 最終スコア: 1754.6 / 読了日: 2026-11-30
>
> 注: 本人によれば、write-up はソースコードとメモをもとに LLM が生成し、本人がレビューして内容に同意したもの。

## 概要

上位プレイヤーの replay で **behavior cloning（BC）による初期化** → **IMPALA（V-trace）で RL ファインチューン**。対戦相手は、現在の方策と過去の凍結チェックポイントのプールを混ぜる。さらに **一定時間遅れて追従する教師** への KL で安定化。RTX 5090 1 枚で約 1 週間。

## 観点別

| 観点 | 内容 |
|---|---|
| family | imitation → reinforce |
| 状態表現 | 惑星集合と、有向の惑星間エッジ。惑星ごとの状態（所有・生産・位置・運動）、時間方向に投影した艦隊の到着予定、ペア特徴（距離・戦術的な余裕）、各種マスク、相対的なプレイヤー ID。連続値は正規化し、一部の離散値は埋め込み |
| 行動設計 | 発射元の惑星ごとに独立に 1 クラスを選ぶ。クラスは「目的地 × 送る艦数のバケット」。不正な行動はマスク |
| モデル | 惑星 / エッジ間の cross-attention ブロックを 16 段（hidden 128、4 head）、到着履歴用の別 attention。value は惑星表現をプールして推定 |
| BC | Kaggle の replay から観測と行動を復元し、RL と同じ行動クラスに変換。マスク付き CE で学習 |
| RL | 非同期の IMPALA（CPU actor 多数 + GPU learner、V-trace で方策の遅れを補正）。損失は V-trace PG + value + entropy + 教師との KL。報酬は勝敗のみ（途中報酬は無効）。2p / 4p 両方を学習 |
| 対戦相手 | 現在の方策 + 学習途中の凍結チェックポイント + 2p / 4p 専用の強いチェックポイント（簡易 league） |
| 教師 | 数十万ステップ前の最近のチェックポイントを教師として読み込み、学習とともに追従させる |
| エンジニアリング | C++ のシミュレータと観測生成（Python の参照実装と照合）、shared memory の rollout バッファ、BF16、torch.compile |
| 提出 | 2p / 4p 別モデルを PyTorch AOTInductor で CPU 向けに書き出し、C++ ランナーから呼ぶ |
| 計算資源 | RTX 5090 1 枚 × 約 1 週間 |

## 本人が重要とした点

- ランダムな自己対戦ではなく BC から始めること（基本動作の発見に計算を使わずに済む）
- 途中報酬の作り込みに頼らず、勝敗だけを報酬にすること
- 過去チェックポイントのプールで相手の多様性を保つこと
- 遅れて追従する教師で RL を安定させること
- 惑星・到着・有向エッジを明示的に表現するモデル
- 十分な試合数を集められる、高速なシミュレーションと推論

## 記載がないもの

- 効かなかった工夫
- 総ステップ数と詳細なハイパラ（GitHub の `python/src/configs/` にあるとのこと）
- BC に使ったプレイヤーと replay の件数
