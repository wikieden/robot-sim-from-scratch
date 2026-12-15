"""第 29 章代码对照：Astribot S1（二指夹爪）叠毛巾与叠衣服综合案例。

本机（Apple Silicon CPU）直接可跑，验证本章 4 个核心工程模块：
1. 双臂协同抛物线弧折轨迹（h = 0.25 L）与微压滑铲捏角高度检查；
2. 折叠定量评测指标：展平度（Coverage Ratio）与 2D 折叠对齐度（Fold IoU）；
3. 物理作弊数据拦截器（布料自穿透率、夹爪穿桌深度、末端加速度尖峰）；
4. RSI 真机增益保持率熔断判定（Retention = ΔSR_real / ΔSR_sim < 40%）。
"""
from __future__ import annotations

import numpy as np


def bimanual_arc_fold_trajectory(
    p_start: np.ndarray, p_target: np.ndarray, num_steps: int = 21
) -> np.ndarray:
    """生成双臂协同弧线抛折轨迹，弧高 h = 0.25 * 水平跨度 L。"""
    p_start = np.asarray(p_start, dtype=float)
    p_target = np.asarray(p_target, dtype=float)
    span = float(np.linalg.norm(p_target[:2] - p_start[:2]))
    arc_h = 0.25 * span
    phases = np.linspace(0.0, 1.0, num_steps)
    traj = (1.0 - phases[:, None]) * p_start[None, :] + phases[:, None] * p_target[None, :]
    traj[:, 2] += 4.0 * arc_h * phases * (1.0 - phases)
    return traj


def cloth_coverage_and_fold_iou(
    folded_box: tuple[float, float, float, float],
    target_box: tuple[float, float, float, float],
    flat_area: float,
) -> dict[str, float | bool]:
    """计算展平度（相对单层理论面积）与 2D 折叠对齐 IoU。

    box 格式：(xmin, ymin, xmax, ymax)，单位 m。
    """
    ax0, ay0, ax1, ay1 = folded_box
    bx0, by0, bx1, by1 = target_box
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = area_a + area_b - inter
    iou = inter / union if union > 0.0 else 0.0
    coverage = area_a / flat_area if flat_area > 0.0 else 0.0
    return {
        "coverage_ratio": round(coverage, 4),
        "fold_iou_2d": round(iou, 4),
        "passed_fold_gate": iou >= 0.80,
    }


def check_physics_cheat_filter(
    self_penetration_rate: float,
    gripper_table_penetration_mm: float,
    max_eef_accel_mps2: float,
) -> dict[str, bool | list[str]]:
    """铁律 3：物理作弊合成轨迹拦截器。"""
    reasons: list[str] = []
    if self_penetration_rate > 0.02:
        reasons.append(f"布料自穿透率 {self_penetration_rate:.1%} > 2%")
    if gripper_table_penetration_mm > 3.0:
        reasons.append(f"夹爪穿桌 {gripper_table_penetration_mm:.1f} mm > 3.0 mm")
    if max_eef_accel_mps2 > 8.0:
        reasons.append(f"末端加速度尖峰 {max_eef_accel_mps2:.1f} m/s^2 > 8.0 m/s^2")
    return {"accepted": len(reasons) == 0, "reject_reasons": reasons}


def rsi_retention_circuit_breaker(
    sim_before: float,
    sim_after: float,
    real_before: float,
    real_after: float,
    min_retention: float = 0.40,
) -> dict[str, float | bool]:
    """铁律 2：计算 RSI 真机增益保持率并判定是否触发熔断。"""
    d_sim = sim_after - sim_before
    d_real = real_after - real_before
    if d_sim <= 1e-6:
        retention = 1.0 if d_real >= 0.0 else 0.0
    else:
        retention = d_real / d_sim
    halt = (d_real < 0.0) or (d_sim > 0.0 and retention < min_retention)
    return {
        "delta_sim_pp": round(d_sim * 100.0, 2),
        "delta_real_pp": round(d_real * 100.0, 2),
        "retention": round(retention, 4),
        "trigger_halt": halt,
    }


if __name__ == "__main__":
    traj = bimanual_arc_fold_trajectory(np.array([0.0, 0.0, 0.01]), np.array([0.40, 0.0, 0.02]))
    print("弧线抛折最高点 z (m):", round(float(traj[:, 2].max()), 4))
    print("折叠验收:", cloth_coverage_and_fold_iou((0.205, 0.0, 0.405, 0.30), (0.20, 0.0, 0.40, 0.30), flat_area=0.12))
    print("物理拦截（正常）:", check_physics_cheat_filter(0.008, 1.2, 3.5))
    print("物理拦截（作弊）:", check_physics_cheat_filter(0.045, 4.2, 11.0))
    print("RSI 熔断测试（+16pp 仿真 / +4pp 真机）:", rsi_retention_circuit_breaker(0.72, 0.88, 0.65, 0.69))
