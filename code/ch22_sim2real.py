"""第 22 章 · sim2real：域随机化范围、保守策略与 ADR：代码对照。

讲义：sim-platforms/notes/lessons/22-sim2real.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch22_sim2real.py

扫不同的域随机化宽度（0% / ±20% / ±50% / ±85% 质量与延迟），
展示"不随机上真机崩、随机太宽策略变保守性能暴跌"的倒 U 型曲线。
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


def main() -> None:
    print("\n第一步：扫域随机化宽度（0% → ±85%），看标称性能 vs 真实分布成功率")
    for r in sweep_dr_width():
        print(
            f"  DR=±{r['dr_width']*100:2.0f}% → 选中 (kp={r['best_kp']:4.1f}, kd={r['best_kd']:4.1f})  "
            f"标称分={r['nominal_score']:.3f}  真实成功率={r['real_sr']*100:5.1f}%  真实分={r['real_score']:.3f}"
        )


if __name__ == "__main__":
    main()
