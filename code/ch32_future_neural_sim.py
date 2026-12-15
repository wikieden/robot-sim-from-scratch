"""第 32 章代码对照：面向未来的神经物理仿真工作流（Warp / Newton / DLSS-NR / 世界模型）。

本机（Apple Silicon CPU）直接可跑，验证：
1. 1→N 多风格数据工厂单位轨迹成本账（C_hybrid(N) = C_phys / N + C_style vs 传统光追重跑）；
2. 可微物理梯度下降反演真实摩擦系数（Real2Sim SysID 最小闭环）；
3. 世界模型生成视频的三筛门禁（轮廓 IoU ≥ 0.92 + 光流平滑 + 无物理幻觉）。
"""
from __future__ import annotations

import numpy as np


def unit_cost_1_to_n(
    n_styles: int,
    c_phys: float = 3.0,
    c_path_tracing: float = 7.0,
    c_style_gen: float = 1.0,
) -> dict[str, float]:
    """比较传统光追每风格重跑 vs Newton 1 次物理 + 世界模型 N 种风格裂变的单轨成本。"""
    c_trad = c_phys + c_path_tracing
    c_hybrid = c_phys / max(1, n_styles) + c_style_gen
    return {
        "n_styles": n_styles,
        "trad_unit_cost": round(c_trad, 4),
        "hybrid_unit_cost": round(c_hybrid, 4),
        "speedup_ratio": round(c_trad / c_hybrid, 2),
    }


def diff_sysid_friction(
    real_slide_dist: float,
    v0: float = 2.0,
    g: float = 9.81,
    mu_init: float = 0.25,
    lr: float = 0.08,
    steps: int = 40,
) -> dict[str, float]:
    """一阶可微物理参数反演：从真机滑行距离 d = v0^2 / (2*mu*g) 反向梯度更新摩擦系数 mu。"""
    mu = float(mu_init)
    for _ in range(steps):
        pred = (v0 ** 2) / (2.0 * mu * g)
        err = pred - real_slide_dist
        # d(pred)/d(mu) = -v0^2 / (2 * mu^2 * g)
        dpred_dmu = -(v0 ** 2) / (2.0 * (mu ** 2) * g)
        grad = 2.0 * err * dpred_dmu
        mu = float(np.clip(mu - lr * grad, 0.05, 2.0))
    pred_final = (v0 ** 2) / (2.0 * mu * g)
    return {
        "mu_est": round(mu, 4),
        "pred_dist_m": round(pred_final, 5),
        "abs_err_m": round(abs(pred_final - real_slide_dist), 6),
    }


def filter_world_model_clip(mask_iou: float, flow_flicker: float, vlm_hallucination: bool) -> bool:
    """离线世界模型多风格裂变三筛门禁。"""
    return (mask_iou >= 0.92) and (flow_flicker <= 0.15) and (not vlm_hallucination)


if __name__ == "__main__":
    print("1→20 风格裂变降本:", unit_cost_1_to_n(20))
    # 真值 mu=0.50 -> d = 4 / (2 * 0.5 * 9.81) = 0.407747 m
    d_real = (2.0 ** 2) / (2.0 * 0.50 * 9.81)
    print("可微 SysID 反演摩擦:", diff_sysid_friction(d_real))
    print("世界模型三筛（正常/幻觉）:", filter_world_model_clip(0.95, 0.08, False), filter_world_model_clip(0.88, 0.08, False))
