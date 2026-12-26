"""第 22 章 · sim2real：域随机化范围、保守策略与 ADR：代码对照。

讲义：sim-platforms/notes/lessons/22-sim2real.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch22_sim2real.py

第一步：机械臂把一个不知道多重的物体推到 1 m 处，前方 1.05 m 就是墙。
按不同的质量随机化宽度各选一个"训练里最好"的策略，再拿到真机质量范围里考：
太窄会撞墙，太宽不撞但很慢，适中又稳又快。
第四步：共享意图算子的玩具例子，以及"连续 n 次全成功"能保证多高的成功率。
"""

import numpy as np

DT, HORIZON = 0.01, 2.0  # 步长、每次试验时长（秒）
DELAY_STEPS = 3  # 指令延迟 30 ms
FORCE_LIMIT = 25.0  # 推力上限（N）
REACH_TOL, WALL_MARGIN, DEADLINE = 0.05, 0.05, 1.5  # 到位误差、冲过头多少算撞墙（m）、最晚到位（秒）
REAL_MASSES = np.linspace(0.7, 1.4, 36)  # 真机上物体的质量范围（kg），训练时不知道

# 候选策略：所有 (kp, kd) 组合
CANDIDATES = np.array([(kp, kd) for kp in np.arange(4.0, 101.0, 4.0) for kd in np.arange(1.0, 20.1, 0.5)])


def rollout(policies: np.ndarray, masses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每个策略 × 每个质量各跑一次，返回 (是否成功, 到位时间)。成功 = 没撞墙，且在期限内停稳。"""
    kp, kd = policies[:, :1], policies[:, 1:]
    m = masses[None, :]
    q = np.zeros((len(policies), len(masses)))
    v, peak, settle = q.copy(), q.copy(), q.copy()
    queue = [np.zeros_like(q)] * (DELAY_STEPS + 1)
    for k in range(int(HORIZON / DT)):
        u = np.clip(kp * (1.0 - q) - kd * v, -FORCE_LIMIT, FORCE_LIMIT)
        queue = queue[1:] + [u]  # 现在算出的力，30 ms 后才生效
        v = v + DT * queue[0] / m
        q = q + DT * v
        peak = np.maximum(peak, q)
        settle = np.where(np.abs(1.0 - q) > REACH_TOL, (k + 1) * DT, settle)
    return (peak - 1.0 < WALL_MARGIN) & (settle < DEADLINE), settle


def train_policy(center: float, width: float) -> np.ndarray:
    """在 center × (1 ± width) 的质量范围里选策略：先比成功率，成功率一样再比谁快。"""
    masses = np.array([center]) if width == 0 else center * np.linspace(1.0 - width, 1.0 + width, 35)
    ok, settle = rollout(CANDIDATES, masses)
    cost = np.where(ok, settle, HORIZON).mean(axis=1)
    return CANDIDATES[np.lexsort((cost, -ok.mean(axis=1)))[0]]


def deploy(policy: np.ndarray, real_masses: np.ndarray = REAL_MASSES) -> dict[str, float]:
    """拿到真机质量范围里考：成功率、平均到位时间、每秒成功次数。"""
    ok, settle = rollout(policy[None, :], real_masses)
    sr, t = float(ok.mean()), float(settle.mean())
    return {"kp": float(policy[0]), "kd": float(policy[1]), "real_sr": sr, "time": t, "per_sec": sr / t}


def sweep_dr_width(center: float = 1.0) -> list[dict[str, float]]:
    """扫随机化宽度，训练中心固定在 center。"""
    return [{"width": w, **deploy(train_policy(center, w))} for w in (0.0, 0.2, 0.4, 0.6, 0.85)]


def toy_action(z: np.ndarray, target: np.ndarray, max_step: float = 0.1) -> np.ndarray:
    """玩具意图算子：输入"想要的变化"target − z，输出限幅后的动作。局部意图和目标意图共用它。"""
    return np.clip(target - z, -max_step, max_step)


def all_success_lower_bound(n: int, confidence: float = 0.95) -> float:
    """连续 n 次全部成功时，成功率的单侧置信下界：解 p^n = 1 − confidence。"""
    if n < 1:
        raise ValueError("n 至少为 1")
    return float((1.0 - confidence) ** (1.0 / n))


def main() -> None:
    print("\n第一步：扫质量随机化宽度（训练中心 1.0 kg，真机 0.7–1.4 kg）")
    for r in sweep_dr_width():
        print(
            f"  ±{r['width'] * 100:2.0f}% → kp={r['kp']:3.0f} kd={r['kd']:4.1f}  真机成功率 {r['real_sr'] * 100:3.0f}%  "
            f"到位 {r['time']:.2f} s  每秒成功 {r['per_sec']:.2f} 次"
        )

    print("\n第一步：同样是 ±40%，中心定准和定偏差多少")
    for center in (1.0, 0.6):
        r = deploy(train_policy(center, 0.4))
        lo, hi = center * 0.6, center * 1.4
        print(f"  中心 {center:.1f} kg（训练范围 {lo:.2f}–{hi:.2f}）→ 真机成功率 {r['real_sr'] * 100:3.0f}%，到位 {r['time']:.2f} s")

    print("\n第四步：同一个意图算子，两种意图给出同一个动作（数字是编的）")
    z, z_next, z_goal = np.array([0.2, 0.1]), np.array([0.3, 0.1]), np.array([0.9, 0.1])
    print(f"  局部意图 {np.round(z_next - z, 3)} → 动作 {np.round(toy_action(z, z_next), 3)}")
    print(f"  目标意图 {np.round(z_goal - z, 3)} → 动作 {np.round(toy_action(z, z_goal), 3)}")

    print("\n第四步：视频里连续 n 次全成功，成功率至少有多高（单侧 95%）")
    for n in (5, 20, 100):
        print(f"  {n:3d} / {n:3d} → ≥ {all_success_lower_bound(n) * 100:.1f}%")


if __name__ == "__main__":
    main()
