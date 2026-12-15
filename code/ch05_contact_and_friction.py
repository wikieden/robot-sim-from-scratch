"""第 5 章 · 接触与摩擦模型：代码对照。

讲义：sim-platforms/notes/lessons/05-contact-and-friction.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch05_contact_and_friction.py

演示互补条件、库仑摩擦锥与金字塔近似的对角线误差（sqrt(2)），
再在 MuJoCo 斜面上扫摩擦系数、condim（1/3/4/6）、金字塔/椭圆锥以及 solref 软接触。
"""

import math
import mujoco
import numpy as np


def pyramid_vs_cone_ratio(angle_deg: float) -> float:
    """四棱锥金字塔摩擦近似在方向角 angle_deg 上的最大切向力与真实圆锥半径之比。"""
    rad = math.radians(angle_deg)
    # 棱锥约束 |fx| <= mu*fn 且 |fy| <= mu*fn，沿方向 (cos a, sin a) 最大半径为 1/max(|cos a|, |sin a|)
    return 1.0 / max(abs(math.cos(rad)), abs(math.sin(rad)))


def mujoco_incline_slide(
    mu: float = 0.5,
    tilt_deg: float = 25.0,
    condim: int = 3,
    cone: str = "elliptic",
    duration: float = 1.0,
) -> dict[str, float]:
    """在倾斜角 tilt_deg 的斜面上放一个静止方块，测 1 s 后的下滑距离。"""
    rad = math.radians(tilt_deg)
    gx = 9.81 * math.sin(rad)
    gz = -9.81 * math.cos(rad)
    xml = f"""
    <mujoco>
      <option timestep="0.002" gravity="{gx:.6f} 0 {gz:.6f}" cone="{cone}"/>
      <worldbody>
        <geom type="plane" size="5 5 0.1" condim="{condim}" friction="{mu} 0.005 0.0001"/>
        <body name="box" pos="0 0 0.1">
          <freejoint/>
          <geom type="box" size="0.1 0.1 0.1" mass="1.0" condim="{condim}" friction="{mu} 0.005 0.0001"/>
        </body>
      </worldbody>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    steps = int(round(duration / 0.002))
    for _ in range(steps):
        mujoco.mj_step(m, d)
    return {
        "mu": mu,
        "tilt_deg": tilt_deg,
        "condim": condim,
        "cone": cone,
        "disp_x": float(d.qpos[0]),
        "vel_x": float(d.qvel[0]),
    }


def mujoco_solref_sweep(timeconst: float, dampratio: float = 1.0) -> dict[str, float]:
    """改变 MuJoCo 软接触参数 solref=(timeconst, dampratio)，测 1 kg 方块落地的最大穿透和回弹高度。"""
    xml = f"""
    <mujoco>
      <option timestep="0.002" gravity="0 0 -9.81"/>
      <worldbody>
        <geom type="plane" size="5 5 0.1" solref="{timeconst} {dampratio}"/>
        <body name="box" pos="0 0 0.5">
          <freejoint/>
          <geom type="box" size="0.1 0.1 0.1" mass="1.0" solref="{timeconst} {dampratio}"/>
        </body>
      </worldbody>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    min_z = 0.5
    max_rebound = 0.0
    touched = False
    for _ in range(600):
        mujoco.mj_step(m, d)
        z = float(d.qpos[2])
        min_z = min(min_z, z)
        if d.ncon > 0:
            touched = True
        if touched and z > max_rebound:
            max_rebound = z
    penetration_mm = max(0.0, (0.1 - min_z) * 1000.0)
    rebound_mm = max(0.0, (max_rebound - 0.1) * 1000.0)
    return {"timeconst": timeconst, "dampratio": dampratio, "penetration_mm": penetration_mm, "rebound_mm": rebound_mm}


def mujoco_spin_condim(condim: int) -> float:
    """给单点接触的球体施加绕竖直轴初角速度 5 rad/s，对比 condim=3（无扭转摩擦）与 condim=4（有扭转摩擦）。"""
    xml = f"""
    <mujoco>
      <option timestep="0.002" gravity="0 0 -9.81"/>
      <worldbody>
        <geom type="plane" size="5 5 0.1" condim="{condim}" friction="0.5 0.1 0.01"/>
        <body name="ball" pos="0 0 0.1">
          <freejoint/>
          <geom type="sphere" size="0.1" mass="1.0" condim="{condim}" friction="0.5 0.1 0.01"/>
        </body>
      </worldbody>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    d.qvel[5] = 5.0
    for _ in range(500):
        mujoco.mj_step(m, d)
    return float(d.qvel[5])


def main() -> None:
    print("\n第一步：库仑摩擦锥 vs 四棱锥金字塔的对角线各向异性")
    for ang in (0.0, 22.5, 45.0):
        print(f"  方向角 {ang:4.1f}°：金字塔/圆锥最大切向力比 = {pyramid_vs_cone_ratio(ang):.4f}")

    print("\n第二步：MuJoCo 斜面临界角（mu = 0.5 → 理论临界角 arctan(0.5) = 26.57°）")
    for tilt in (24.0, 26.0, 27.5, 30.0):
        r = mujoco_incline_slide(mu=0.5, tilt_deg=tilt, condim=3, cone="elliptic")
        print(f"  倾角 {tilt:4.1f}° → 1 s 下滑位移 = {r['disp_x']:.4f} m  末速度 = {r['vel_x']:.4f} m/s")

    print("\n第三步：condim=3（无扭转摩擦）vs condim=4（有扭转摩擦）的旋转衰减")
    print(f"  condim=3 → 1 s 后角速度 = {mujoco_spin_condim(3):.4f} rad/s（几乎不减速）")
    print(f"  condim=4 → 1 s 后角速度 = {mujoco_spin_condim(4):.4f} rad/s（扭转摩擦刹住）")

    print("\n第四步：软接触 solref=(timeconst, dampratio) 决定穿透与回弹")
    for tc, dr in ((0.005, 1.0), (0.02, 1.0), (0.08, 1.0), (0.02, 0.2)):
        s = mujoco_solref_sweep(tc, dr)
        print(f"  solref=({tc:.3f}, {dr:.1f}) → 最大穿透 = {s['penetration_mm']:5.2f} mm  回弹高度 = {s['rebound_mm']:6.2f} mm")


if __name__ == "__main__":
    main()
