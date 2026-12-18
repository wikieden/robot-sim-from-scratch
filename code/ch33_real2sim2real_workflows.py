"""第 33 章代码对照：Real2Sim2Real 四大闭环工作流实战。

本机（Apple Silicon CPU）直接可跑，验证：
1. ASAP 动力学残差模型：用最小二乘拟合仿真与真机的单步动力学偏差 Δq，对比拟合前后跟踪误差；
2. Real2Sim2Real 四范式自动选型路由器（按主要 Gap 来源推荐 ASAP / RialTo / NuRec / RSI 飞轮）；
3. 多轮 Real2Sim2Real 迭代增益保持率验收门禁（Retention ≥ 40%）。
"""
from __future__ import annotations

import numpy as np


def fit_and_eval_delta_action(seed: int = 42) -> dict[str, float]:
    """模拟 ASAP 残差动作模型：拟合真机与仿真之间的线性+非线性动力学残差。"""
    rng = np.random.default_rng(seed)
    n_samples, dim = 200, 4
    features = rng.normal(0.0, 1.0, size=(n_samples, dim))  # [q, qd, a, a_prev]
    true_w = np.array([0.08, -0.15, 0.12, -0.06])
    sim_next = 0.5 * features[:, 0] + 0.1 * features[:, 2]
    real_next = sim_next + features @ true_w + rng.normal(0.0, 0.005, size=n_samples)

    rmse_before = float(np.sqrt(np.mean((real_next - sim_next) ** 2)))
    w_hat, *_ = np.linalg.lstsq(features, real_next - sim_next, rcond=None)
    cal_next = sim_next + features @ w_hat
    rmse_after = float(np.sqrt(np.mean((real_next - cal_next) ** 2)))
    return {
        "rmse_before_rad": round(rmse_before, 5),
        "rmse_after_rad": round(rmse_after, 5),
        "error_reduction_pct": round((1.0 - rmse_after / rmse_before) * 100.0, 2),
    }


def route_real2sim2real_paradigm(primary_gap: str) -> str:
    """按核心痛点路由至对应的 Real2Sim2Real 范式。"""
    table = {
        "dynamics": "ASAP 动力学残差型（Delta Action Model）",
        "layout": "RialTo / Digital Cousins 场景重建与数字表亲型",
        "lighting": "COMPASS + Omniverse NuRec 3DGS 神经重建型",
        "long_tail": "失败回流 RSI 飞轮型（难例拓扑放大 + 保持率熔断）",
    }
    if primary_gap not in table:
        raise ValueError(f"Unknown gap type: {primary_gap}")
    return table[primary_gap]


def check_r2s2r_round(sim_delta_pp: float, real_delta_pp: float, mmrv: float) -> dict[str, float | bool]:
    """单轮 Real2Sim2Real 放行门禁：MMRV ≤ 0.08 且真机增益保持率 ≥ 40%。"""
    retention = real_delta_pp / sim_delta_pp if sim_delta_pp > 1e-6 else 0.0
    passed = (mmrv <= 0.08) and (retention >= 0.40) and (real_delta_pp > 0.0)
    return {"retention": round(retention, 4), "mmrv": mmrv, "passed": passed}


if __name__ == "__main__":
    print("ASAP 残差校准效果:", fit_and_eval_delta_action())
    print("路由示例 (lighting):", route_real2sim2real_paradigm("lighting"))
    print("迭代放行 (+20pp 仿真 / +11pp 真机, MMRV=0.05):", check_r2s2r_round(20.0, 11.0, 0.05))
