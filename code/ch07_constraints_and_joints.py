"""第 7 章 · 约束与关节：代码对照。

讲义：sim-platforms/notes/lessons/07-constraints-and-joints.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch07_constraints_and_joints.py

对比无稳定化、Baumgarte 稳定化与 XPBD 在刚性杆 / 链条约束上的漂移，
再演示 MuJoCo 的等式约束（闭链 <connect>）与关节限位。
"""

import math
import mujoco
import numpy as np


def pendulum_constraint_drift(mode: str = "none", dt: float = 0.01, duration: float = 5.0, alpha: float = 10.0, beta: float = 10.0) -> dict[str, float]:
    """用最大坐标 (x, y) + 长度约束 C = 0.5*(x^2+y^2-L^2) = 0 模拟 L=1 m 单摆，对比无稳定化与 Baumgarte。"""
    L = 1.0
    g = 9.81
    pos = np.array([L, 0.0], dtype=float)
    vel = np.array([0.0, 0.0], dtype=float)
    steps = int(round(duration / dt))
    max_drift = 0.0
    for _ in range(steps):
        C = 0.5 * (float(pos @ pos) - L * L)
        J = pos.copy()  # dC/dq = [x, y]
        Cd = float(J @ vel)
        Jdot_v = float(vel @ vel)
        f_ext = np.array([0.0, -g])
        # J * (f_ext + J^T * lam) + Jdot_v = -2*alpha*Cd - beta^2*C (Baumgarte)
        stab = (-2.0 * alpha * Cd - (beta * beta) * C) if mode == "baumgarte" else 0.0
        lam = (stab - Jdot_v - float(J @ f_ext)) / float(J @ J)
        acc = f_ext + J * lam
        vel = vel + dt * acc
        pos = pos + dt * vel
        drift = abs(float(np.linalg.norm(pos)) - L)
        max_drift = max(max_drift, drift)
    return {"mode": mode, "max_drift_mm": max_drift * 1000.0, "final_len": float(np.linalg.norm(pos))}


def xpbd_chain(n_links: int = 10, link_len: float = 0.2, dt: float = 0.01, steps: int = 300, compliance: float = 0.0, substeps: int = 4) -> dict[str, float]:
    """用 XPBD 求解 10 节柔性/刚性链条的距离约束，测最大杆长误差。"""
    n_pts = n_links + 1
    pos = np.zeros((n_pts, 2), dtype=float)
    for i in range(n_pts):
        pos[i, 0] = i * link_len
    vel = np.zeros_like(pos)
    inv_m = np.ones(n_pts, dtype=float)
    inv_m[0] = 0.0  # 根节点固定

    h = dt / substeps
    alpha_tilde = compliance / (h * h)
    max_err = 0.0
    for _ in range(steps):
        for _ in range(substeps):
            prev = pos.copy()
            vel[1:, 1] -= 9.81 * h
            pos[1:] += vel[1:] * h
            for i in range(n_links):
                diff = pos[i + 1] - pos[i]
                dist = float(np.linalg.norm(diff))
                if dist < 1e-12:
                    continue
                c = dist - link_len
                w_sum = inv_m[i] + inv_m[i + 1]
                dlam = -c / (w_sum + alpha_tilde)
                n_vec = diff / dist
                pos[i] -= inv_m[i] * dlam * n_vec
                pos[i + 1] += inv_m[i + 1] * dlam * n_vec
            vel[1:] = (pos[1:] - prev[1:]) / h
        segs = np.linalg.norm(pos[1:] - pos[:-1], axis=1)
        max_err = max(max_err, float(np.max(np.abs(segs - link_len))))
    return {"n_links": n_links, "compliance": compliance, "max_len_err_mm": max_err * 1000.0, "tip_y": float(pos[-1, 1])}


def mujoco_closed_loop_connect() -> dict[str, float]:
    """MuJoCo 用 <equality><connect> 把开放运动树闭合，验证连接点漂移极小。"""
    xml = """
    <mujoco>
      <option timestep="0.002" gravity="0 0 -9.81"/>
      <worldbody>
        <body name="a" pos="0 0 1">
          <joint type="hinge" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.02" mass="1"/>
          <site name="tip_a" pos="0.5 0 0"/>
        </body>
        <body name="b" pos="1 0 1">
          <joint type="hinge" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 -0.5 0 0" size="0.02" mass="1"/>
          <site name="tip_b" pos="-0.5 0 0"/>
        </body>
      </worldbody>
      <equality>
        <connect site1="tip_a" site2="tip_b" solref="0.005 1.0"/>
      </equality>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    max_gap = 0.0
    for _ in range(500):
        mujoco.mj_step(m, d)
        gap = float(np.linalg.norm(d.site_xpos[0] - d.site_xpos[1]))
        max_gap = max(max_gap, gap)
    return {"max_gap_mm": max_gap * 1000.0, "nefc": int(d.nefc)}


def main() -> None:
    print("\n第一步：最大坐标单摆约束漂移——无稳定化 vs Baumgarte")
    r_none = pendulum_constraint_drift("none")
    r_baum = pendulum_constraint_drift("baumgarte")
    print(f"  无稳定化  最大杆长漂移 = {r_none['max_drift_mm']:7.2f} mm  末态杆长 = {r_none['final_len']:.4f} m")
    print(f"  Baumgarte 最大杆长漂移 = {r_baum['max_drift_mm']:7.2f} mm  末态杆长 = {r_baum['final_len']:.4f} m")

    print("\n第二步：XPBD 10 节链条——刚性（compliance=0）vs 弹性（compliance=1e-4）")
    x0 = xpbd_chain(compliance=0.0)
    x1 = xpbd_chain(compliance=1e-4)
    print(f"  XPBD compliance=0     最大杆长误差 = {x0['max_len_err_mm']:6.2f} mm  末端 y = {x0['tip_y']:.3f} m")
    print(f"  XPBD compliance=1e-4  最大杆长误差 = {x1['max_len_err_mm']:6.2f} mm  末端 y = {x1['tip_y']:.3f} m")

    print("\n第三步：MuJoCo <equality><connect> 闭链约束")
    mc = mujoco_closed_loop_connect()
    print(f"  1 s 内闭链连接点最大缝隙 = {mc['max_gap_mm']:.3f} mm  活跃约束行数 nefc = {mc['nefc']}")


if __name__ == "__main__":
    main()
