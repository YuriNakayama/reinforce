# experiment-plan スキル（準備中）

> 作成日: 2026-12-13 / 状態: 工程の記録を集めている段階。スキル本体（`SKILL.md`）はまだ書いていない

調査結果から「検証 → 実験 → 仮説 → エビデンス」の検証計画を作り、エビデンスを仮のデータでユーザーと合意するまでの流れを、後でスキルにする。そのための記録置き場。

| 場所 | 内容 |
|---|---|
| `worklog/<yyyymmdd>_<対象>/process.md` | 実際に行った工程の記録（入力・作業・成果物・手戻り） |
| `worklog/<yyyymmdd>_<対象>/issues.md` | 難しかった点、重要な点、論点。それぞれにスキルへの示唆を付ける |

## スキルの置き場所について

- スキルのフォルダは `.claude/skills/experiment-plan/` に用意した（空のフォルダ `worklog/20261213_orbit_wars_top_solution/` まで作成済み）。
- ただし、この記録を書いたセッションはワークツリーを共有しているだけのサイドチャットで、`.claude/` 配下にファイルを書けなかった。そのため記録はここ（`docs/plans/experiment_plan_skill/`）に置いている。
- ワークツリーの持ち主のセッションで、`worklog/` を `.claude/skills/experiment-plan/` に移すか、このままここを正本にするかを決める。

## スキルにするときの注意

- 既存の `rl-experiment-plan`（学習 case の 1 イテレーション分の `iterN_plan.md` を書く）と名前が近い。役割の違いを description に明記する。
- スキルの正本はハブ（`~/project/98_skills`）。リポジトリで作ったら `hub.py import` で取り込む。
