"""第 2 章 · 运动方程与时间积分：代码对照。

讲义：sim-platforms/notes/lessons/02-equations-and-integration.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch02_equations_and_integration.py

本模块用 NumPy 写出四种经典积分器（显式欧拉、半隐式欧拉、隐式欧拉、RK4），
在无阻尼单摆和刚性弹簧上对比能量漂移与稳定性，再和 MuJoCo 的 Euler / implicitfast / RK4 对照。
"""

import math
import mujoco
import numpy as np


def pendulum_energy(theta: float, omega: float, g: float = 9.81, length: float = 1.0, mass: float = 1.0) -> float:
    """计算单摆的机械能 E = 0.5*m*(L*omega)^2 + m*g*L*(1 - cos(theta))。"""
    kinetic = 0.5 * mass * (length * omega) ** 2
    potential = mass * g * length * (1.0 - math.cos(theta))
    return kinetic + potential


def step_explicit_euler(theta: float, omega: float, dt: float, g: float = 9.81, length: float = 1.0) -> tuple[float, float]:
    """显式欧拉：用当前速度更新位置，用当前位置更新速度。"""
    alpha = -(g / length) * math.sin(theta)
    theta_next = theta + dt * omega
    omega_next = omega + dt * alpha
    return theta_next, omega_next


def step_semi_implicit_euler(theta: float, omega: float, dt: float, g: float = 9.81, length: float = 1.0) -> tuple[float, float]:
    """半隐式（辛）欧拉：先更新速度，再用新速度更新位置。"""
    alpha = -(g / length) * math.sin(theta)
    omega_next = omega + dt * alpha
    theta_next = theta + dt * omega_next
    return theta_next, omega_next


def step_implicit_euler(
    theta: float, omega: float, dt: float, g: float = 9.81, length: float = 1.0, iters: int = 8
) -> tuple[float, float]:
    """隐式欧拉：用牛顿迭代求解 theta_{k+1} = theta_k + dt*omega_{k+1}。"""
    th = theta
    k = g / length
    for _ in range(iters):
        # F(th) = th - theta - dt*omega + dt^2 * k * sin(th) = 0
        f_val = th - theta - dt * omega + (dt * dt * k) * math.sin(th)
        df_val = 1.0 + (dt * dt * k) * math.cos(th)
        th -= f_val / df_val
    omega_next = omega - dt * k * math.sin(th)
    return th, omega_next


def step_rk4(theta: float, omega: float, dt: float, g: float = 9.81, length: float = 1.0) -> tuple[float, float]:
    """四阶龙格–库塔（RK4）：步内四次采样加权平均斜率。"""
    k = g / length

    def deriv(th: float, om: float) -> tuple[float, float]:
        return om, -k * math.sin(th)

    k1_th, k1_om = deriv(theta, omega)
    k2_th, k2_om = deriv(theta + 0.5 * dt * k1_th, omega + 0.5 * dt * k1_om)
    k3_th, k3_om = deriv(theta + 0.5 * dt * k2_th, omega + 0.5 * dt * k2_om)
    k4_th, k4_om = deriv(theta + dt * k3_th, omega + dt * k3_om)
    theta_next = theta + (dt / 6.0) * (k1_th + 2.0 * k2_th + 2.0 * k3_th + k4_th)
    omega_next = omega + (dt / 6.0) * (k1_om + 2.0 * k2_om + 2.0 * k3_om + k4_om)
    return theta_next, omega_next


INTEGRATORS = {
    "explicit_euler": step_explicit_euler,
    "semi_implicit": step_semi_implicit_euler,
    "implicit_euler": step_implicit_euler,
    "rk4": step_rk4,
}


def simulate_pendulum(
    method: str, dt: float, duration: float = 10.0, theta0: float = 1.0, omega0: float = 0.0
) -> dict[str, float]:
    """运行单摆仿真并返回初始能量、末态能量与能量漂移。"""
    stepper = INTEGRATORS[method]
    steps = int(round(duration / dt))
    th, om = theta0, omega0
    e0 = pendulum_energy(th, om)
    max_e_err = 0.0
    for _ in range(steps):
        th, om = stepper(th, om, dt)
        e_now = pendulum_energy(th, om)
        max_e_err = max(max_e_err, abs(e_now - e0))
    e_end = pendulum_energy(th, om)
    return {
        "method": method,
        "dt": dt,
        "steps": steps,
        "theta_end": th,
        "e0": e0,
        "e_end": e_end,
        "energy_drift": e_end - e0,
        "max_abs_drift": max_e_err,
    }


def stiff_spring_stability(stiffness: float = 5000.0, damping: float = 10.0, dt: float = 0.02, steps: int = 200) -> dict[str, float]:
    """比较显式欧拉与隐式欧拉在刚性弹簧（k=5000, dt=0.02）上的稳定性。"""
    # 显式欧拉
    x_exp, v_exp = 1.0, 0.0
    max_exp = 1.0
    for _ in range(steps):
        a = -stiffness * x_exp - damping * v_exp
        x_exp = x_exp + dt * v_exp
        v_exp = v_exp + dt * a
        max_exp = max(max_exp, abs(x_exp))
        if max_exp > 1e6:
            break

    # 全隐式欧拉（线性系统直接闭式解）
    # (1 + dt*d + dt^2*k) * v_{k+1} = v_k - dt*k*x_k
    x_imp, v_imp = 1.0, 0.0
    max_imp = 1.0
    denom = 1.0 + dt * damping + (dt * dt) * stiffness
    for _ in range(steps):
        v_imp = (v_imp - dt * stiffness * x_imp) / denom
        x_imp = x_imp + dt * v_imp
        max_imp = max(max_imp, abs(x_imp))

    return {"max_abs_explicit": max_exp, "max_abs_implicit": max_imp, "x_end_implicit": x_imp}


def mujoco_pendulum(integrator: str = "Euler", dt: float = 0.01, duration: float = 10.0, theta0: float = 1.0) -> dict[str, float]:
    """在 MuJoCo 中跑同一根无阻尼单摆，比较 Euler / implicitfast / RK4 的能量漂移。"""
    xml = f"""
    <mujoco>
      <option timestep="{dt}" integrator="{integrator}" gravity="0 0 -9.81"/>
      <worldbody>
        <body name="pendulum" pos="0 0 0">
          <joint name="hinge" type="hinge" axis="0 1 0" damping="0"/>
          <inertial pos="0 0 -1" mass="1.0" diaginertia="1e-9 1e-9 1e-9"/>
          <geom type="sphere" pos="0 0 -1" size="0.05" contype="0" conaffinity="0"/>
        </body>
      </worldbody>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    d.qpos[0] = theta0
    mujoco.mj_forward(m, d)
    e0 = pendulum_energy(float(d.qpos[0]), float(d.qvel[0]))
    steps = int(round(duration / dt))
    for _ in range(steps):
        mujoco.mj_step(m, d)
    e_end = pendulum_energy(float(d.qpos[0]), float(d.qvel[0]))
    return {
        "integrator": integrator,
        "dt": dt,
        "e0": e0,
        "e_end": e_end,
        "energy_drift": e_end - e0,
        "theta_end": float(d.qpos[0]),
    }


def main() -> None:
    print("\n第一步：单摆初始能量（theta0 = 1.0 rad, L = 1.0 m, m = 1.0 kg）")
    e0 = pendulum_energy(1.0, 0.0)
    print(f"E0 = m*g*L*(1 - cos(1.0)) = {e0:.4f} J")

    print("\n第二步：四种积分器在 dt = 0.05 s 跑 10 s 的能量漂移")
    for name in INTEGRATORS:
        r = simulate_pendulum(name, dt=0.05, duration=10.0)
        print(f"  {name:15s}  E_end={r['e_end']:9.4f} J  drift={r['energy_drift']:+9.4f} J  max|dE|={r['max_abs_drift']:8.4f}")

    print("\n第三步：步长缩小（dt = 0.05 → 0.01 → 0.002 s）看误差收敛")
    for dt in (0.05, 0.01, 0.002):
        r_semi = simulate_pendulum("semi_implicit", dt=dt, duration=10.0)
        r_rk4 = simulate_pendulum("rk4", dt=dt, duration=10.0)
        print(f"  dt={dt:.3f}s  semi_implicit max|dE|={r_semi['max_abs_drift']:.6f}  RK4 max|dE|={r_rk4['max_abs_drift']:.2e}")

    print("\n第四步：刚性弹簧（k=5000, d=10, dt=0.02）显式发散 vs 隐式稳定")
    s = stiff_spring_stability()
    print(f"  显式欧拉 max|x| = {s['max_abs_explicit']:.2e}（发散）  隐式欧拉 max|x| = {s['max_abs_implicit']:.4f}, x_end = {s['x_end_implicit']:.4f}")

    print("\n第五步：MuJoCo 4.1 同一单摆（dt = 0.05 s, 10 s）三种积分器对照")
    for integ in ("Euler", "implicitfast", "RK4"):
        r = mujoco_pendulum(integ, dt=0.05, duration=10.0)
        print(f"  MuJoCo {integ:12s}  E_end={r['e_end']:.4f} J  drift={r['energy_drift']:+.6f} J")


if __name__ == "__main__":
    main()
