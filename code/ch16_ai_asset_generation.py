"""第 16 章 · AI 资产构建：代码对照。

讲义：sim-platforms/notes/lessons/16-ai-asset-generation.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch16_ai_asset_generation.py

演示 AI 生成 3D 资产（看着对、物理不对）的自动验收流水线：
尺度检查、按体积与材料密度自动补质量、静置防倒测试与质心偏移检测。
"""

import mujoco
import numpy as np


MATERIAL_DENSITY = {
    "plastic": 950.0,    # kg/m^3
    "wood": 650.0,
    "ceramic": 2400.0,
    "aluminum": 2700.0,
}


def estimate_mass_from_bbox(size_xyz: tuple[float, float, float], material: str = "ceramic", fill_ratio: float = 0.25) -> float:
    """按包围盒体积 × 填充率 × 材料密度估算合理质量，防 AI 资产给出 100 kg 马克杯。"""
    vol = size_xyz[0] * size_xyz[1] * size_xyz[2] * fill_ratio
    return vol * MATERIAL_DENSITY[material]


def verify_ai_asset_stability(com_offset_x: float = 0.0, half_w: float = 0.04, half_h: float = 0.06, mass: float = 0.35) -> dict[str, float]:
    """在 MuJoCo 里测一个生成马克杯静置 1 s 是否倾倒（质心偏出底面支撑多边形即倒）。"""
    xml = f"""
    <mujoco>
      <option timestep="0.002" gravity="0 0 -9.81"/>
      <worldbody>
        <geom type="plane" size="2 2 0.1"/>
        <body name="mug" pos="0 0 {half_h}">
          <freejoint/>
          <inertial pos="{com_offset_x} 0 0" mass="{mass}" diaginertia="1e-4 1e-4 1e-4"/>
          <geom type="box" size="{half_w} {half_w} {half_h}"/>
        </body>
      </worldbody>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    for _ in range(500):
        mujoco.mj_step(m, d)
    # 四元数 w,x,y,z 转竖直轴 z 的余弦（1.0=直立，0.0=倒平）
    qw, qx, qy, qz = d.qpos[3:7]
    up_z = 1.0 - 2.0 * (qx * qx + qy * qy)
    tilt_deg = float(np.degrees(np.arccos(np.clip(up_z, -1.0, 1.0))))
    return {"com_offset_cm": com_offset_x * 100.0, "tilt_deg": tilt_deg, "tipped_over": tilt_deg > 15.0}


def main() -> None:
    print("\n第一步：按包围盒体积与材料密度自动补合理质量（10×10×12 cm 陶瓷马克杯）")
    m_mug = estimate_mass_from_bbox((0.10, 0.10, 0.12), material="ceramic", fill_ratio=0.12)
    print(f"  估算质量 = {m_mug:.3f} kg（约 346 g，符合真实马克杯）")

    print("\n第二步：AI 资产静置物理验收——正常质心 vs 偏心坏资产（质心偏出底面 4.5 cm）")
    r_ok = verify_ai_asset_stability(com_offset_x=0.01)
    r_bad = verify_ai_asset_stability(com_offset_x=0.045)
    print(f"  质心偏 1.0 cm → 1 s 倾角 = {r_ok['tilt_deg']:5.1f}°  倾倒={r_ok['tipped_over']}")
    print(f"  质心偏 4.5 cm → 1 s 倾角 = {r_bad['tilt_deg']:5.1f}°  倾倒={r_bad['tipped_over']}（自动打回！）")


if __name__ == "__main__":
    main()
