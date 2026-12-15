"""第 3 章 · 刚体与多体动力学：代码对照。

讲义：sim-platforms/notes/lessons/03-rigid-multibody-dynamics.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch03_rigid_multibody_dynamics.py

用 NumPy 写平面双连杆的逆动力学（RNEA 等价解析式）、质量矩阵（CRBA）和正动力学，
并与 MuJoCo 的 mj_rne / mj_fullM / mj_forward 逐项对数（误差 < 1e-9）。
"""

import math
import mujoco
import numpy as np


def two_link_mass_matrix(
    q: tuple[float, float], m1: float = 1.0, m2: float = 1.0, l1: float = 1.0, l2: float = 1.0
) -> np.ndarray:
    """平面双连杆（点质量在杆末端）的 2×2 广义质量矩阵 M(q)。"""
    _, q2 = q
    c2 = math.cos(q2)
    m11 = (m1 + m2) * l1 * l1 + m2 * l2 * l2 + 2.0 * m2 * l1 * l2 * c2
    m12 = m2 * l2 * l2 + m2 * l1 * l2 * c2
    m22 = m2 * l2 * l2
    return np.array([[m11, m12], [m12, m22]], dtype=float)


def two_link_coriolis_gravity(
    q: tuple[float, float],
    qd: tuple[float, float],
    m1: float = 1.0,
    m2: float = 1.0,
    l1: float = 1.0,
    l2: float = 1.0,
    g: float = 9.81,
) -> np.ndarray:
    """平面双连杆（q=0 时竖直向下，绕 y 轴正转）的科里奥利/离心项 + 重力项 C(q, qd) + g(q)。"""
    q1, q2 = q
    qd1, qd2 = qd
    s2 = math.sin(q2)
    h = m2 * l1 * l2 * s2
    c1 = -h * (2.0 * qd1 * qd2 + qd2 * qd2)
    c2 = h * qd1 * qd1
    g1 = (m1 + m2) * g * l1 * math.sin(q1) + m2 * g * l2 * math.sin(q1 + q2)
    g2 = m2 * g * l2 * math.sin(q1 + q2)
    return np.array([c1 + g1, c2 + g2], dtype=float)


def two_link_rnea(
    q: tuple[float, float],
    qd: tuple[float, float],
    qdd: tuple[float, float],
    m1: float = 1.0,
    m2: float = 1.0,
    l1: float = 1.0,
    l2: float = 1.0,
    g: float = 9.81,
) -> np.ndarray:
    """逆动力学：给定 (q, qd, qdd)，求所需关节力矩 tau = M(q)qdd + C(q,qd) + g(q)。"""
    M = two_link_mass_matrix(q, m1, m2, l1, l2)
    bias = two_link_coriolis_gravity(q, qd, m1, m2, l1, l2, g)
    return M @ np.asarray(qdd, dtype=float) + bias


def two_link_forward_dynamics(
    q: tuple[float, float],
    qd: tuple[float, float],
    tau: tuple[float, float],
    m1: float = 1.0,
    m2: float = 1.0,
    l1: float = 1.0,
    l2: float = 1.0,
    g: float = 9.81,
) -> np.ndarray:
    """正动力学（CRBA + 线性求解）：给定 (q, qd, tau)，求加速度 qdd = M^{-1}(tau - bias)。"""
    M = two_link_mass_matrix(q, m1, m2, l1, l2)
    bias = two_link_coriolis_gravity(q, qd, m1, m2, l1, l2, g)
    return np.linalg.solve(M, np.asarray(tau, dtype=float) - bias)


def coordinate_counts(n_links: int, planar: bool = False) -> dict[str, int]:
    """对比约化坐标（关节角）与最大坐标（每节独立位姿 + 约束）的自由度规模。"""
    dof_per_body = 3 if planar else 6
    constraints_per_hinge = 2 if planar else 5
    return {
        "reduced_dofs": n_links,
        "reduced_constraints": 0,
        "maximal_dofs": n_links * dof_per_body,
        "maximal_constraints": n_links * constraints_per_hinge,
    }


def mujoco_two_link_check(
    q: tuple[float, float] = (0.5, -0.8),
    qd: tuple[float, float] = (0.3, -0.4),
    tau: tuple[float, float] = (1.5, -0.5),
) -> dict[str, object]:
    """在 MuJoCo 中建立同一双连杆，取出 mj_fullM / qfrc_bias / qacc 与 NumPy 对数。"""
    xml = """
    <mujoco>
      <option gravity="0 0 -9.81"/>
      <worldbody>
        <body name="link1" pos="0 0 0">
          <joint name="j1" type="hinge" axis="0 -1 0" damping="0"/>
          <inertial pos="0 0 -1" mass="1.0" diaginertia="1e-12 1e-12 1e-12"/>
          <body name="link2" pos="0 0 -1">
            <joint name="j2" type="hinge" axis="0 -1 0" damping="0"/>
            <inertial pos="0 0 -1" mass="1.0" diaginertia="1e-12 1e-12 1e-12"/>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    d.qpos[:] = q
    d.qvel[:] = qd
    d.qfrc_applied[:] = tau
    mujoco.mj_forward(m, d)

    M_mj = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, M_mj)
    bias_mj = d.qfrc_bias.copy()
    qacc_mj = d.qacc.copy()

    M_np = two_link_mass_matrix(q)
    bias_np = two_link_coriolis_gravity(q, qd)
    qacc_np = two_link_forward_dynamics(q, qd, tau)
    return {
        "M_mj": M_mj,
        "M_np": M_np,
        "M_err": float(np.max(np.abs(M_mj - M_np))),
        "bias_mj": bias_mj,
        "bias_np": bias_np,
        "bias_err": float(np.max(np.abs(bias_mj - bias_np))),
        "qacc_mj": qacc_mj,
        "qacc_np": qacc_np,
        "qacc_err": float(np.max(np.abs(qacc_mj - qacc_np))),
    }


def main() -> None:
    q = (0.5, -0.8)
    qd = (0.3, -0.4)
    tau = (1.5, -0.5)

    print("\n第一步：约化坐标 vs 最大坐标（7 轴机械臂和 30 自由度人形）")
    for n in (2, 7, 30):
        c = coordinate_counts(n, planar=False)
        print(f"  {n:2d} 节：约化 {c['reduced_dofs']:2d} 自由度（0 约束） | 最大 {c['maximal_dofs']:3d} 自由度（{c['maximal_constraints']:3d} 约束）")

    print("\n第二步：平面双连杆质量矩阵 M(q) 与构型相关")
    for q2 in (0.0, math.pi / 2, math.pi):
        M = two_link_mass_matrix((0.0, q2))
        print(f"  q2={math.degrees(q2):5.1f}°  M11={M[0,0]:.3f}  M12={M[0,1]:.3f}  M22={M[1,1]:.3f}")

    print("\n第三步：逆动力学（RNEA）与正动力学（CRBA）对数 MuJoCo")
    r = mujoco_two_link_check(q, qd, tau)
    print(f"  M(q) 最大误差      = {r['M_err']:.2e}")
    print(f"  bias(C+g) 最大误差 = {r['bias_err']:.2e}")
    print(f"  qacc 最大误差      = {r['qacc_err']:.2e}")
    print(f"  正动力学 qacc      = {np.round(r['qacc_np'], 4)}")


if __name__ == "__main__":
    main()
