"""第 31 章代码对照：刚性精密装配与拧瓶盖 Sim-to-Real。

本机（Apple Silicon CPU）直接可跑，验证：
1. 任务空间各向异性阻抗力控与过载截断（防 1.5 mm 偏置卡死）；
2. MuJoCo 4.1 实跑对比 condim=3（拧盖空转）vs condim=4（扭转摩擦生效）；
3. 精密装配三项验收闸门（成功率、峰值力 < 20 N、耗时 < 6 s）。
"""
from __future__ import annotations

import mujoco
import numpy as np


def impedance_wrench(
    pos_err: np.ndarray,
    vel: np.ndarray,
    kp: np.ndarray,
    kd: np.ndarray,
    f_max: float = 25.0,
) -> np.ndarray:
    """各向异性任务空间阻抗力控：横向低刚度顺倒角滑入，总力限幅防过载。"""
    f = np.asarray(kp, dtype=float) * np.asarray(pos_err, dtype=float) - np.asarray(kd, dtype=float) * np.asarray(vel, dtype=float)
    norm = float(np.linalg.norm(f))
    if norm > f_max:
        f = f * (f_max / norm)
    return f


def compare_torsional_cap_spin(condim: int) -> float:
    """MuJoCo 4.1 实跑：球形指尖单点压紧自旋瓶盖，对比 condim=3 vs 4 的剩余角速度。"""
    xml = f"""
    <mujoco>
      <option timestep="0.002" cone="elliptic" noslip_iterations="4"/>
      <worldbody>
        <geom type="plane" size="1 1 0.1" condim="{condim}" friction="0.9 0.03 0.0001"/>
        <body pos="0 0 0.05">
          <freejoint/>
          <geom type="sphere" size="0.05" mass="0.3" condim="{condim}" friction="0.9 0.03 0.0001"/>
        </body>
      </worldbody>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    d.qvel[5] = 10.0  # 初始绕 z 轴自旋 10 rad/s
    for _ in range(250):  # 0.5 s
        mujoco.mj_step(m, d)
    return float(abs(d.qvel[5]))


def evaluate_assembly_gate(success_rate: float, peak_force_n: float, duration_s: float) -> dict[str, bool]:
    """精密装配三项验收闸门。"""
    return {
        "sr_ok": success_rate >= 0.90,
        "force_ok": peak_force_n < 20.0,
        "time_ok": duration_s < 6.0,
        "passed": (success_rate >= 0.90) and (peak_force_n < 20.0) and (duration_s < 6.0),
    }


if __name__ == "__main__":
    f = impedance_wrench(np.array([0.0015, 0.0, -0.005]), np.zeros(3), np.array([150.0, 150.0, 1200.0]), np.array([10.0, 10.0, 40.0]))
    print("阻抗力控输出 (N):", np.round(f, 3))
    print("condim=3 剩余角速度 (rad/s):", round(compare_torsional_cap_spin(3), 3))
    print("condim=4 剩余角速度 (rad/s):", round(compare_torsional_cap_spin(4), 3))
    print("装配验收:", evaluate_assembly_gate(0.93, 14.2, 4.5))
