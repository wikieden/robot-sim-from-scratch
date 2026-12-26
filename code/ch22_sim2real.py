"""第 22 章 · sim2real：域随机化范围、保守策略与 ADR：代码对照。

讲义：sim-platforms/notes/lessons/22-sim2real.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch22_sim2real.py

扫不同的域随机化宽度（0% / ±20% / ±50% / ±85% 质量与延迟），
展示"不随机上真机崩、随机太宽策略变保守性能暴跌"的倒 U 型曲线。
第四步：共享意图算子的玩具例子，以及"连续 n 次全成功"能保证多高的成功率。
"""

import numpy as np


def evaluate_policy_across_masses(kp: float, kd: float, masses: np.ndarray, dt: float = 0.01, steps: int = 100) -> dict[str, float]:
    """测试一组 PD 策略在不同真实质量下的成功率（稳态误差 < 0.08 且超调 < 35%）与平均响应速度。"""
    ok = 0
    scores = []
    for m in masses:
        q, v = 0.0, 0.0
        max_q = 0.0
        for _ in range(steps):
            tau = np.clip(kp * (1.0 - q) - kd * v, -40.0, 40.0)
            v += dt * (tau / m)
            q += dt * v
            max_q = max(max_q, q)
        err = abs(1.0 - q)
        overshoot = max(0.0, max_q - 1.0)
        success = (err < 0.08) and (overshoot < 0.35)
        ok += int(success)
        scores.append(max(0.0, 1.0 - err - 0.5 * overshoot))
    return {"success_rate": ok / len(masses), "mean_score": float(np.mean(scores))}


def sweep_dr_width() -> list[dict[str, float]]:
    """按不同训练域随机化宽度选出最优策略，再统一在真实分布（m ∈ [0.7, 1.4] kg）上评测。"""
    real_masses = np.linspace(0.7, 1.4, 15)
    candidates = [(kp, kd) for kp in (8.0, 15.0, 25.0, 40.0, 60.0) for kd in (2.0, 4.0, 7.0, 12.0)]
    results = []
    for width in (0.0, 0.25, 0.50, 0.85):
        train_masses = np.array([1.0]) if width == 0.0 else np.linspace(1.0 - width, 1.0 + width, 9)
        best_pol = max(candidates, key=lambda c: evaluate_policy_across_masses(c[0], c[1], train_masses)["mean_score"])
        real_eval = evaluate_policy_across_masses(best_pol[0], best_pol[1], real_masses)
        nom_eval = evaluate_policy_across_masses(best_pol[0], best_pol[1], np.array([1.0]))
        results.append({
            "dr_width": width,
            "best_kp": best_pol[0],
            "best_kd": best_pol[1],
            "nominal_score": nom_eval["mean_score"],
            "real_sr": real_eval["success_rate"],
            "real_score": real_eval["mean_score"],
        })
    return results


def toy_action(z: np.ndarray, target: np.ndarray, max_step: float = 0.1) -> np.ndarray:
    """玩具意图算子：输入"想要的变化"target − z，输出限幅后的动作。局部意图和目标意图共用它。"""
    return np.clip(target - z, -max_step, max_step)


def all_success_lower_bound(n: int, confidence: float = 0.95) -> float:
    """连续 n 次全部成功时，成功率的单侧置信下界：解 p^n = 1 − confidence。"""
    if n < 1:
        raise ValueError("n 至少为 1")
    return float((1.0 - confidence) ** (1.0 / n))


def main() -> None:
    print("\n第一步：扫域随机化宽度（0% → ±85%），看标称性能 vs 真实分布成功率")
    for r in sweep_dr_width():
        print(
            f"  DR=±{r['dr_width']*100:2.0f}% → 选中 (kp={r['best_kp']:4.1f}, kd={r['best_kd']:4.1f})  "
            f"标称分={r['nominal_score']:.3f}  真实成功率={r['real_sr']*100:5.1f}%  真实分={r['real_score']:.3f}"
        )

    print("\n第四步：同一个意图算子，两种意图给出同一个动作（数字是编的）")
    z, z_next, z_goal = np.array([0.2, 0.1]), np.array([0.3, 0.1]), np.array([0.9, 0.1])
    print(f"  局部意图 {np.round(z_next - z, 3)} → 动作 {np.round(toy_action(z, z_next), 3)}")
    print(f"  目标意图 {np.round(z_goal - z, 3)} → 动作 {np.round(toy_action(z, z_goal), 3)}")

    print("\n第四步：视频里连续 n 次全成功，成功率至少有多高（单侧 95%）")
    for n in (5, 20, 100):
        print(f"  {n:3d} / {n:3d} → ≥ {all_success_lower_bound(n) * 100:.1f}%")


if __name__ == "__main__":
    main()
