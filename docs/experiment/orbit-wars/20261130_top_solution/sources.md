# Orbit Wars 上位解法調査: 情報源

> 調査開始: 2026-11-30
> コンペの状態: **終了済み**（Featured Simulation Competition、2026-04-16 開始。LB は「final standings」と表示され、現在は Late Submission のみ受付）。4,730 チーム
> 本文の取得方法: Kaggle の write-up は JavaScript で描画されるため、ブラウザで開いて本文テキストを読んだ（単純な HTTP 取得では空のページしか返らない）
> 要約の方針: 各 `solutions/*.md` は自分の言葉による要約で、原文やコードは転載していない

## 最終 LB（上位 13）

| 順位 | チーム | スコア | write-up | 要約 |
|---|---|---|---|---|
| 1 | Isaiah @ Tufa Labs | 1865.1 | あり | [rank01](solutions/rank01_isaiah_tufa_labs.md) |
| 2 | Hober Malloc (simjeg) | 1800.1 | あり | [rank02](solutions/rank02_simjeg.md) |
| 3 | Felix M Neumann | 1772.1 | あり | [rank03](solutions/rank03_felix_m_neumann.md) |
| 4 | Jake Will | 1758.2 | あり（Discussion） | [rank04](solutions/rank04_jake_will.md) |
| 5 | TonyK | 1754.6 | あり | [rank05](solutions/rank05_tonyk.md) |
| 6 | flg | 1754.2 | あり | [rank06](solutions/rank06_flg.md) |
| 7 | Audun Ljone Henriksen | 1717.3 | あり | [rank07](solutions/rank07_audun_ljone_henriksen.md) |
| 8 | Ender | 1701.0 | あり | [rank08](solutions/rank08_ender.md) |
| 9 | Boey | 1687.1 | あり | [rank09](solutions/rank09_boey.md) |
| 10 | Xiangyu Liu | 1681.5 | あり | [rank10](solutions/rank10_xiangyu_liu.md) |
| 11 | moriiiiiiiiim | 1642.2 | あり | [rank11](solutions/rank11_moriiiiiiiiim.md) |
| 12 | One Man Wrecking Machine | 1640.3 | 見つからず | — |
| 13 | Luca | 1640.0 | あり | [rank13](solutions/rank13_luca.md) |

出典: [Leaderboard](https://www.kaggle.com/competitions/orbit-wars/leaderboard)（2026-11-30 閲覧）

## 読了した情報源

| 順位 | 種別 | 著者 | 公開日 | URL |
|---|---|---|---|---|
| 1 | write-up | Isaiah Pressman | 2026-07-10 | https://www.kaggle.com/competitions/orbit-wars/writeups/1st-place-solution-scaling-reinforcement-learnin |
| 1 | blog | Isaiah Pressman (Tufa Labs) | 2026-07-18 | https://tufalabs.ai/research/orbit-wars/ |
| 2 | write-up | simjeg | 2026-07-08 | https://www.kaggle.com/competitions/orbit-wars/writeups/2nd-place-solution-for-orbit-wars |
| 3 | write-up | Felix M Neumann（推定） | 2026-07-08 | https://www.kaggle.com/competitions/orbit-wars/writeups/3rd-place-ab-in-den-orbit |
| 4 | discussion | Jake Will | — | https://www.kaggle.com/competitions/orbit-wars/discussion/723325 |
| 5 | write-up | TonyK | 2026-07-20 | https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-5th-place-solution |
| 6 | write-up | flg | 2026-07-24 | https://www.kaggle.com/competitions/orbit-wars/writeups/6th-rl-league-search-with-a-custom-edge-atte |
| 7 | write-up | Audun Ljone Henriksen | 2026-07-23 | https://www.kaggle.com/competitions/orbit-wars/writeups/7th-place-solution-how-structured-experiments-sa |
| 8 | write-up | Billy Bradley (sinking-point) | 2026-07-08 | https://www.kaggle.com/competitions/orbit-wars/writeups/8th-place-how-i-made-ender |
| 9 | write-up | Boey | 2026-07-20 | https://www.kaggle.com/competitions/orbit-wars/writeups/9th-place-solution-end-to-end-jax-ppo |
| 10 | write-up | Xiangyu Liu | 2026-07-21 | https://www.kaggle.com/competitions/orbit-wars/writeups/10th-place-solution |
| 11 | write-up | qistripute ほか | 2026-07-20 | https://www.kaggle.com/competitions/orbit-wars/writeups/11th-place-solution-standing-on-the-shoulders-of |
| 13 | write-up | Luca (yijieyuan) | 2026-07-08 | https://www.kaggle.com/competitions/orbit-wars/writeups/13th-place-solo-gold-solution |

## 公開コード（write-up からのリンク、未読）

| 順位 | リポジトリ |
|---|---|
| 5 | https://github.com/tonykozlovsky/orbit-wars-2026-pub |
| 8 | https://github.com/sinking-point/ender |
| 9 | https://github.com/CJBoey/kaggle-orbit-wars |
| 10 | https://github.com/xiangyu-liu-dev/orbit-wars |
| 11 | https://github.com/msdsm/kaggle-orbit-wars-11th-solution |
| 13 | https://github.com/yijieyuan/kaggle-orbitwar |

1・2 位も write-up でコードの公開に触れているが、リンク先 URL は本文テキストから取得できなかった。

## 未読の関連情報源

| 種別 | タイトル | URL | 備考 |
|---|---|---|---|
| discussion | N < 10th (🤞) Solution for Orbit Wars | https://www.kaggle.com/competitions/orbit-wars/discussion/713276 | 2 位 simjeg による締切直後の投稿（write-up の前身と推測） |
| discussion | FLG's solution: RL + league + short rollout search with custom edge attention | https://www.kaggle.com/competitions/orbit-wars/discussion/713519 | 6 位 write-up の前身と推測 |
| discussion | How I made Ender | https://www.kaggle.com/competitions/orbit-wars/discussion/713483 | 8 位 write-up の前身と推測 |
| discussion | Recap of Competition - Congratulations to the Winners! | https://www.kaggle.com/competitions/orbit-wars/discussion/723920 | 主催者のまとめ |
| discussion | Rookie RL trajectory: implementing GRPO for adversarial games from scratch | https://www.kaggle.com/competitions/orbit-wars/discussion/713408 | CPMP（48 位） |
| write-up | Implementing a critic free RL in adversarial games from scratch | https://www.kaggle.com/competitions/orbit-wars/writeups/implementing-a-critic-free-rl-in-adversarial-games | CPMP |
| discussion | Sharing our RL lessons so far（3-comet） | — | 複数の上位 write-up が参考にしたと言及。URL は未確認 |
| write-up | 中位の解法（55 / 60 / 80 / 110 / 151 / 220 / 381 位） | Discussion 検索「place solution」 | 上位解法の調査範囲外 |
