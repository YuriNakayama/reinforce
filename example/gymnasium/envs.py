"""Per-environment settings for the Gymnasium examples.

Each EnvSpec says how an evaluation episode is classified (the first outcome is
the success case), which behavior metrics are extracted from its trajectory,
and what the report should draw (return range, solved line, metric notes).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Trajectory:
    obs: np.ndarray  # (T + 1, obs_dim): includes the final observation
    actions: np.ndarray  # (T,)
    rewards: np.ndarray  # (T,)
    terminated: bool  # False = cut by the time limit


@dataclass(frozen=True)
class Outcome:
    key: str
    label: str  # long label (legend)
    short: str  # short label (tags, tables)


@dataclass(frozen=True)
class Metric:
    """A per-episode behavior metric (averaged over eval episodes)."""

    key: str
    label: str
    note: str
    ref: float | None = None  # dashed reference line (limit, goal, ...)
    y_min: float | None = None
    y_max: float | None = None


@dataclass(frozen=True)
class EnvSpec:
    key: str
    gym_id: str
    label: str
    task: str  # one-line description of the task
    reward: str  # how the reward is defined
    return_range: tuple[float, float]  # y range for return charts
    solved: float  # return threshold considered "solved"
    outcomes: tuple[Outcome, ...]  # outcomes[0] = success
    classify: Callable[[Trajectory], str]
    behavior: Callable[[Trajectory], dict[str, float]]
    metrics: tuple[Metric, ...]
    extras: tuple[str, ...] = field(default=())  # extra `uv --with` packages


# --- CartPole-v1 -------------------------------------------------------------
CART_X_LIMIT: float = 2.4
POLE_THETA_LIMIT: float = 12 * 2 * math.pi / 360


def _cartpole_classify(tr: Trajectory) -> str:
    if not tr.terminated:
        return "survived"
    return "pole_fell" if abs(tr.obs[-1][2]) > POLE_THETA_LIMIT else "cart_out"


def _cartpole_behavior(tr: Trajectory) -> dict[str, float]:
    return {
        "mean_abs_angle_deg": float(np.degrees(np.mean(np.abs(tr.obs[:, 2])))),
        "max_abs_x": float(np.max(np.abs(tr.obs[:, 0]))),
        "right_ratio": float(np.mean(tr.actions == 1)),
    }


CARTPOLE = EnvSpec(
    key="cartpole",
    gym_id="CartPole-v1",
    label="CartPole",
    task="台車を左右に押して、上に立てたポールを倒さずに保つ。",
    reward="毎ステップ +1（倒れたステップも +1）。500 ステップで打ち切り。",
    return_range=(0, 500),
    solved=475,
    outcomes=(
        Outcome("survived", "500 ステップ到達", "到達"),
        Outcome("cart_out", "カートが端から出て失敗", "カート逸脱"),
        Outcome("pole_fell", "ポールが倒れて失敗", "ポール転倒"),
    ),
    classify=_cartpole_classify,
    behavior=_cartpole_behavior,
    metrics=(
        Metric(
            "mean_abs_angle_deg",
            "ポールの平均傾き（°）",
            "ポール角度の絶対値の平均。倒れる限界は 12°。",
            12,
            0,
        ),
        Metric(
            "max_abs_x",
            "カートの最大移動距離",
            "中央からの最大距離。2.4 を超えるとカート逸脱。",
            2.4,
            0,
            2.6,
        ),
        Metric("right_ratio", "右に押した割合", "0.5 なら左右均等。", 0.5, 0, 1),
    ),
)


# --- Acrobot-v1 --------------------------------------------------------------
ACROBOT_FAST: int = 100  # rl-zoo "solved" is return >= -100, i.e. <= ~100 steps


def _acrobot_classify(tr: Trajectory) -> str:
    if not tr.terminated:
        return "timeout"
    return "fast" if len(tr.actions) <= ACROBOT_FAST else "slow"


def _acrobot_behavior(tr: Trajectory) -> dict[str, float]:
    c1, s1, c2, s2 = tr.obs[:, 0], tr.obs[:, 1], tr.obs[:, 2], tr.obs[:, 3]
    height = -c1 - (c1 * c2 - s1 * s2)  # tip height; the goal is > 1
    return {
        "max_height": float(np.max(height)),
        "torque_ratio": float(np.mean(tr.actions != 1)),
    }


ACROBOT = EnvSpec(
    key="acrobot",
    gym_id="Acrobot-v1",
    label="Acrobot",
    task="2 関節の振り子の関節にトルクをかけ、先端を横線（高さ 1）より上まで振り上げる。",
    reward="毎ステップ −1、振り上げたら終了（報酬 0）。500 ステップで打ち切り。早いほど高得点。",
    return_range=(-500, 0),
    solved=-100,
    outcomes=(
        Outcome("fast", f"{ACROBOT_FAST} ステップ以内に振り上げ", "速く成功"),
        Outcome("slow", f"{ACROBOT_FAST} ステップ超かけて振り上げ", "遅く成功"),
        Outcome("timeout", "500 ステップで時間切れ", "時間切れ"),
    ),
    classify=_acrobot_classify,
    behavior=_acrobot_behavior,
    metrics=(
        Metric(
            "max_height",
            "先端の最高到達点",
            "−2（真下）〜 2（真上）。1 を超えるとゴール。",
            1,
            -2,
            2,
        ),
        Metric(
            "torque_ratio",
            "トルクをかけた割合",
            "3 択（−1 / 0 / +1）のうち 0 以外を選んだ割合。",
            None,
            0,
            1,
        ),
    ),
)


# --- MountainCar-v0 ----------------------------------------------------------
MOUNTAINCAR_FAST: int = 110  # rl-zoo "solved" is return >= -110


def _mountaincar_classify(tr: Trajectory) -> str:
    if not tr.terminated:
        return "timeout"
    return "fast" if len(tr.actions) <= MOUNTAINCAR_FAST else "slow"


def _mountaincar_behavior(tr: Trajectory) -> dict[str, float]:
    return {
        "max_position": float(np.max(tr.obs[:, 0])),
        "push_ratio": float(np.mean(tr.actions != 1)),
    }


MOUNTAINCAR = EnvSpec(
    key="mountaincar",
    gym_id="MountainCar-v0",
    label="MountainCar",
    task="力の弱い車を左右に揺すって勢いをつけ、右の山頂（位置 0.5）まで登らせる。",
    reward="毎ステップ −1、山頂に着いたら終了。200 ステップで打ち切り。ゴール以外に手がかりがない。",
    return_range=(-200, 0),
    solved=-110,
    outcomes=(
        Outcome("fast", f"{MOUNTAINCAR_FAST} ステップ以内に登頂", "速く成功"),
        Outcome("slow", f"{MOUNTAINCAR_FAST} ステップ超かけて登頂", "遅く成功"),
        Outcome("timeout", "200 ステップで時間切れ", "時間切れ"),
    ),
    classify=_mountaincar_classify,
    behavior=_mountaincar_behavior,
    metrics=(
        Metric(
            "max_position",
            "最も右に到達した位置",
            "−1.2〜0.6。0.5 に達するとゴール。",
            0.5,
            -1.2,
            0.6,
        ),
        Metric(
            "push_ratio",
            "加速した割合",
            "3 択（左 / 何もしない / 右）のうち押した割合。",
            None,
            0,
            1,
        ),
    ),
)


# --- LunarLander-v3 ----------------------------------------------------------
PAD_HALF_WIDTH: float = 0.2  # landing pad spans x in [-0.2, 0.2] (obs units)


def _lunar_classify(tr: Trajectory) -> str:
    if not tr.terminated:
        return "timeout"
    # Termination reward: +100 when the lander comes to rest, -100 on crash /
    # leaving the screen.
    return "landed" if tr.rewards[-1] > 0 else "crashed"


def _lunar_behavior(tr: Trajectory) -> dict[str, float]:
    last = tr.obs[-1]
    return {
        "final_abs_x": float(abs(last[0])),
        "final_speed": float(math.hypot(last[2], last[3])),
        "main_engine_ratio": float(np.mean(tr.actions == 2)),
    }


LUNARLANDER = EnvSpec(
    key="lunarlander",
    gym_id="LunarLander-v3",
    label="LunarLander",
    task="メインエンジンと左右の姿勢制御エンジンを使い、着陸船を旗の間のパッドに静かに着陸させる。",
    reward=(
        "パッドへの接近・減速・水平姿勢で加点、脚の接地 +10、エンジン噴射で減点。"
        "静止して着陸 +100、墜落 −100。1000 ステップで打ち切り。200 以上で解決。"
    ),
    return_range=(-400, 320),
    solved=200,
    outcomes=(
        Outcome("landed", "着陸して静止", "着陸"),
        Outcome("crashed", "墜落・画面外", "墜落"),
        Outcome("timeout", "1000 ステップで時間切れ（浮遊）", "時間切れ"),
    ),
    classify=_lunar_classify,
    behavior=_lunar_behavior,
    metrics=(
        Metric(
            "final_abs_x",
            "終了時のパッド中心からのずれ",
            "0.2 以内ならパッド上。",
            PAD_HALF_WIDTH,
            0,
        ),
        Metric(
            "final_speed", "終了時の速さ", "0 に近いほど静かに止まれている。", None, 0
        ),
        Metric(
            "main_engine_ratio",
            "メインエンジンを噴射した割合",
            "噴射のたびに報酬が少し減る。",
            None,
            0,
            1,
        ),
    ),
    extras=("gymnasium[box2d]",),
)


ENVS: dict[str, EnvSpec] = {
    s.key: s for s in (CARTPOLE, ACROBOT, MOUNTAINCAR, LUNARLANDER)
}
