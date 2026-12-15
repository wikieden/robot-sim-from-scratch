"""第 14 章 · 场景与资产：URDF / MJCF / USD：代码对照。

讲义：sim-platforms/notes/lessons/14-assets-urdf-mjcf-usd.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch14_assets_urdf_mjcf_usd.py

实现可复用的 MuJoCo 资产自动体检脚本（质量、惯量正定性、碰撞体、关节限位、执行器覆盖），
对比"健康资产"与故意埋雷的"坏资产"（零质量、缺执行器、尺度放大 1000 倍毫米当米）。
"""

import mujoco
import numpy as np


GOOD_ARM_XML = """
<mujoco>
  <worldbody>
    <body name="link1" pos="0 0 0.5">
      <joint name="j1" type="hinge" axis="0 1 0" range="-1.57 1.57" armature="0.02"/>
      <inertial pos="0 0 -0.25" mass="2.0" diaginertia="0.05 0.05 0.02"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.04"/>
      <body name="link2" pos="0 0 -0.5">
        <joint name="j2" type="hinge" axis="0 1 0" range="-2.0 2.0" armature="0.01"/>
        <inertial pos="0 0 -0.2" mass="1.2" diaginertia="0.02 0.02 0.01"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.4" size="0.035"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="a1" joint="j1" kp="40" forcerange="-50 50"/>
    <position name="a2" joint="j2" kp="30" forcerange="-30 30"/>
  </actuator>
</mujoco>
"""

BAD_ARM_XML = """
<mujoco>
  <worldbody>
    <body name="link1" pos="0 0 500">
      <joint name="j1" type="hinge" axis="0 1 0"/>
      <inertial pos="0 0 -250" mass="1e-6" diaginertia="1e-9 1e-9 1e-9"/>
      <geom type="capsule" fromto="0 0 0 0 0 -500" size="40"/>
    </body>
  </worldbody>
</mujoco>
"""


def audit_mjcf_asset(xml: str) -> dict[str, object]:
    """对 MJCF 资产执行 5 项核心体检：质量、惯量、尺度、关节限位、执行器覆盖。"""
    m = mujoco.MjModel.from_xml_string(xml)
    issues: list[str] = []

    masses = m.body_mass[1:]  # 跳过 worldbody
    if len(masses) > 0 and float(masses.min()) < 1e-3:
        issues.append(f"异常极小质量: min={masses.min():.2e} kg（疑似单位错或未设密度）")

    inertias = m.body_inertia[1:]
    if len(inertias) > 0 and float(inertias.min()) < 1e-6:
        issues.append(f"异常极小惯量: min={inertias.min():.2e} kg·m²（积分易发散）")

    max_extent = float(m.stat.extent)
    if max_extent > 20.0:
        issues.append(f"尺度疑似毫米当米: extent={max_extent:.1f} m")

    unbounded = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt) if not m.jnt_limited[i]]
    if unbounded:
        issues.append(f"未设关节限位: {unbounded}")

    if m.nu < m.njnt:
        issues.append(f"执行器数量({m.nu}) < 关节数({m.njnt})，存在欠驱动或漏写执行器")

    return {
        "n_bodies": int(m.nbody - 1),
        "n_joints": int(m.njnt),
        "n_actuators": int(m.nu),
        "extent_m": max_extent,
        "issues": issues,
        "passed": len(issues) == 0,
    }


def main() -> None:
    print("\n第一步：体检健康双连杆资产")
    g = audit_mjcf_asset(GOOD_ARM_XML)
    print(f"  bodies={g['n_bodies']} joints={g['n_joints']} actuators={g['n_actuators']} extent={g['extent_m']:.2f} m  通过={g['passed']}")

    print("\n第二步：体检埋雷坏资产（毫米当米 + 极小质量惯量 + 无关节限位 + 无执行器）")
    b = audit_mjcf_asset(BAD_ARM_XML)
    print(f"  通过={b['passed']}  检出问题数={len(b['issues'])}：")
    for item in b["issues"]:
        print(f"    - {item}")


if __name__ == "__main__":
    main()
