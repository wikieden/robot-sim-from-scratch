"""第 23 章 · real2sim（一）：系统辨识：代码对照。

讲义：sim-platforms/notes/lessons/23-real2sim-sysid.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch23_real2sim_sysid.py

把一组真实的关节参数（damping, armature）藏起来当"真机"，用多频正弦激励轨迹采样，
再通过黑盒坐标搜索反推出物理参数，验证系统辨识的误差收敛。
"""

import math
import mujoco
import numpy as np


def simulate_joint_excitation(damping: float, armature: float, steps: int = 200, dt: float = 0.005) -> np.ndarray:
    """用双频正弦力矩激励单关节，返回角度轨迹 q(t)。"""
    xml = f"""
    <mujoco>
      <option timestep="{dt}" gravity="0 0 -9.81"/>
      <worldbody>
        <body name="arm" pos="0 0 0">
          <joint name="j" type="hinge" axis="0 1 0" damping="{damping}" armature="{armature}"/>
          <inertial pos="0 0 -0.4" mass="1.5" diaginertia="0.04 0.04 0.01"/>
        </body>
      </worldbody>
      <actuator><motor joint="j"/></actuator>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    qs = np.zeros(steps)
    for k in range(steps):
        t = k * dt
        d.ctrl[0] = 6.0 * math.sin(2.0 * math.pi * 1.5 * t) + 3.0 * math.cos(2.0 * math.pi * 3.7 * t)
        mujoco.mj_step(m, d)
        qs[k] = float(d.qpos[0])
    return qs


def identify_damping_armature(true_damping: float = 0.65, true_armature: float = 0.08) -> dict[str, float]:
    """用多尺度网格/坐标搜索从激励轨迹反推 (damping, armature)。"""
    q_real = simulate_joint_excitation(true_damping, true_armature)
    est_d, est_a = 0.1, 0.01
    best_loss = float(np.mean((simulate_joint_excitation(est_d, est_a) - q_real) ** 2))
    init_loss = best_loss

    for step_d, step_a in ((0.2, 0.04), (0.05, 0.01), (0.01, 0.002)):
        for _ in range(8):
            improved = False
            for dd, da in ((step_d, 0), (-step_d, 0), (0, step_a), (0, -step_a)):
                cd, ca = max(0.0, est_d + dd), max(0.0, est_a + da)
                loss = float(np.mean((simulate_joint_excitation(cd, ca) - q_real) ** 2))
                if loss < best_loss:
                    best_loss, est_d, est_a = loss, cd, ca
                    improved = True
            if not improved:
                break

    return {
        "true_damping": true_damping,
        "est_damping": est_d,
        "true_armature": true_armature,
        "est_armature": est_a,
        "init_rmse_rad": math.sqrt(init_loss),
        "final_rmse_rad": math.sqrt(best_loss),
    }


def main() -> None:
    print("\n第一步：隐藏真机参数 (damping=0.65, armature=0.08)，用激励轨迹反推")
    r = identify_damping_armature()
    print(f"  辨识前轨迹 RMSE = {r['init_rmse_rad']:.4f} rad → 辨识后 = {r['final_rmse_rad']:.5f} rad")
    print(f"  damping : 真值 {r['true_damping']:.3f}  辨识值 {r['est_damping']:.3f}")
    print(f"  armature: 真值 {r['true_armature']:.3f}  辨识值 {r['est_armature']:.3f}")


if __name__ == "__main__":
    main()
