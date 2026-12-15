"""第 30 章代码对照：Unitree G1 人形全身运控 Sim-to-Real 全流程。

本机（Apple Silicon CPU）直接可跑，验证：
1. Isaac Lab (BFS) ↔ MuJoCo (DFS) 按关节名双向重排；
2. 悬空二分法 50 Hz 轨迹 RMSE 放行闸门（< 0.05 rad）；
3. 部署端安全护栏：倾角 > 35° 自动切软着陆纯阻尼（kp=0, kd=5）。
"""
from __future__ import annotations

import numpy as np


def build_joint_remap(src_names: list[str], dst_names: list[str]) -> np.ndarray:
    """生成下标数组 idx，使 dst_vec = src_vec[idx]。"""
    pos = {name: i for i, name in enumerate(src_names)}
    return np.array([pos[n] for n in dst_names], dtype=int)


def suspended_bisect_rmse(q_isaac: np.ndarray, q_mujoco: np.ndarray, threshold_rad: float = 0.05) -> dict[str, float | bool]:
    """计算悬空二分法双引擎轨迹 RMSE 并判断是否通过放行线。"""
    diff = np.asarray(q_isaac, dtype=float) - np.asarray(q_mujoco, dtype=float)
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    return {"rmse_rad": round(rmse, 5), "passed": rmse < threshold_rad}


def safety_shield_pd(
    q: np.ndarray,
    qd: np.ndarray,
    q_des: np.ndarray,
    kp: float,
    kd: float,
    tilt_deg: float,
    tilt_limit_deg: float = 35.0,
    tau_limit: float = 80.0,
) -> dict[str, np.ndarray | str]:
    """部署端安全护栏：倾角超限时自动切软着陆纯阻尼（kp=0, kd=5）。"""
    if abs(tilt_deg) > tilt_limit_deg:
        tau = np.clip(-5.0 * qd, -tau_limit, tau_limit)
        return {"mode": "soft_damping_halt", "tau": tau}
    tau = np.clip(kp * (q_des - q) - kd * qd, -tau_limit, tau_limit)
    return {"mode": "normal_pd", "tau": tau}


if __name__ == "__main__":
    bfs = ["L_hip", "R_hip", "L_knee", "R_knee", "L_ankle", "R_ankle"]
    dfs = ["L_hip", "L_knee", "L_ankle", "R_hip", "R_knee", "R_ankle"]
    idx = build_joint_remap(bfs, dfs)
    q_bfs = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    print("BFS -> DFS 重排:", q_bfs[idx])
    print("悬空对齐:", suspended_bisect_rmse(q_bfs[idx], q_bfs[idx] + 0.015))
    print("护栏倾角 40°:", safety_shield_pd(np.zeros(6), np.ones(6), np.ones(6), 150.0, 4.0, tilt_deg=40.0)["mode"])
