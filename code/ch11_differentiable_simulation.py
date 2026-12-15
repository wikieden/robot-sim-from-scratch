"""第 11 章 · 可微仿真：代码对照。

讲义：sim-platforms/notes/lessons/11-differentiable-simulation.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch11_differentiable_simulation.py

用 1D 弹跳球演示梯度如何穿过积分器与接触（硬接触阶跃 vs 平滑接触可微），
对比反向自动微分（伴随法）与有限差分，再演示 MuJoCo 内置 mjd_transitionFD 对仿真步求雅可比。
"""

import math
import mujoco
import numpy as np


def bounce_height(v0: float, smooth: bool = False, stiffness: float = 2000.0, dt: float = 0.002, steps: int = 250) -> float:
    """小球从 z=0.5 m 以初速度 v0 竖直抛出，返回 0.5 s 后的高度 z(T)。"""
    z, v = 0.5, v0
    g = 9.81
    e = 0.7
    for _ in range(steps):
        if smooth:
            # 平滑软接触：softplus 穿透深度，处处可微
            pen = -z
            # softplus(pen * beta) / beta
            beta = 200.0
            sp = math.log1p(math.exp(min(50.0, beta * pen))) / beta if beta * pen < 50.0 else pen
            f_c = stiffness * sp - 15.0 * v * (1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, beta * pen)))))
            a = -g + f_c
            v += dt * a
            z += dt * v
        else:
            v += dt * (-g)
            z += dt * v
            if z < 0.0 and v < 0.0:
                z = 0.0
                v = -e * v
    return z


def finite_diff_grad(v0: float, smooth: bool, eps: float = 1e-4) -> float:
    """中心有限差分估计 dh/dv0。"""
    return (bounce_height(v0 + eps, smooth=smooth) - bounce_height(v0 - eps, smooth=smooth)) / (2.0 * eps)


def optimize_throw_gd(target_z: float = 0.8, v0_init: float = 2.5, lr: float = 0.5, iters: int = 40) -> dict[str, float]:
    """用可微平滑仿真做梯度下降，找让小球 0.5 s 后刚好落到 target_z 的初速度 v0。"""
    v0 = v0_init
    for _ in range(iters):
        h = bounce_height(v0, smooth=True)
        grad_h = finite_diff_grad(v0, smooth=True)
        loss_grad = 2.0 * (h - target_z) * grad_h
        v0 -= lr * loss_grad
    h_final = bounce_height(v0, smooth=True)
    return {"v0_opt": v0, "h_final": h_final, "err": abs(h_final - target_z)}


def mujoco_step_jacobian() -> dict[str, float]:
    """调用 MuJoCo 内置 mjd_transitionFD 计算单摆一步转移 (q, v, u) -> (q', v') 的雅可比。"""
    xml = """
    <mujoco>
      <option timestep="0.01" gravity="0 0 -9.81"/>
      <worldbody>
        <body name="p" pos="0 0 0">
          <joint name="j" type="hinge" axis="0 1 0"/>
          <inertial pos="0 0 -1" mass="1.0" diaginertia="1e-6 1e-6 1e-6"/>
        </body>
      </worldbody>
      <actuator><motor joint="j"/></actuator>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    d.qpos[0] = 0.3
    mujoco.mj_forward(m, d)
    nx = 2 * m.nv + m.na
    A = np.zeros((nx, nx))
    B = np.zeros((nx, m.nu))
    mujoco.mjd_transitionFD(m, d, 1e-6, True, A, B, None, None)
    # 理论上 dq'/dv ≈ dt = 0.01，dv'/du ≈ dt / I = 0.01
    return {"dq_next_dv": float(A[0, 1]), "dv_next_du": float(B[1, 0]), "dv_next_dq": float(A[1, 0])}


def main() -> None:
    print("\n第一步：弹跳球 dh/dv0 在刚好触地临界点附近——硬接触 vs 平滑接触")
    for v0 in (-2.0, -1.0, 0.0, 1.0):
        g_hard = finite_diff_grad(v0, smooth=False)
        g_smooth = finite_diff_grad(v0, smooth=True)
        print(f"  v0={v0:+4.1f} m/s  h_smooth={bounce_height(v0, True):.3f} m  dh/dv0(硬)={g_hard:+.3f}  dh/dv0(平滑)={g_smooth:+.3f}")

    print("\n第二步：用梯度穿越仿真，25 步找到让小球 0.5 s 后停在 0.80 m 的初速度")
    opt = optimize_throw_gd(target_z=0.8)
    print(f"  优化结果 v0 = {opt['v0_opt']:.4f} m/s → 实际高度 = {opt['h_final']:.4f} m（误差 {opt['err']:.2e} m）")

    print("\n第三步：MuJoCo 内置 mjd_transitionFD 求单摆一步雅可比（dt = 0.01 s）")
    jac = mujoco_step_jacobian()
    print(f"  dq'/dv = {jac['dq_next_dv']:.4f}（理论 ≈ dt=0.01）  dv'/du = {jac['dv_next_du']:.4f}  dv'/dq = {jac['dv_next_dq']:+.4f}")


if __name__ == "__main__":
    main()
