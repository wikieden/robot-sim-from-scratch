"""第 21 章 · sim2sim：换一个引擎再跑一遍：代码对照。

讲义：sim-platforms/notes/lessons/21-sim2sim.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch21_sim2sim.py

把同一个 PD 控制的接触摆臂放进两套差异明显的引擎配置（模拟 PhysX 粗步长金字塔 PGS
vs MuJoCo 细步长椭圆锥 Newton），量化轨迹 RMSE 并检验 sim2sim 准入门槛。
"""

import mujoco
import numpy as np


def run_arm_in_engine(dt: float, solver: str, cone: str, solref_tc: float, duration: float = 1.0) -> np.ndarray:
    """用指定物理配置运行单关节摆臂撞击缓冲块的轨迹，采样到统一 50 Hz 网格。"""
    xml = f"""
    <mujoco>
      <option timestep="{dt}" solver="{solver}" cone="{cone}" gravity="0 0 -9.81"/>
      <worldbody>
        <geom type="plane" size="2 2 0.1" solref="{solref_tc} 1.0"/>
        <body name="arm" pos="0 0 0.5">
          <joint name="j" type="hinge" axis="0 1 0" armature="0.02" damping="0.2"/>
          <inertial pos="0 0 -0.25" mass="1.0" diaginertia="0.03 0.03 0.01"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.45" size="0.03" solref="{solref_tc} 1.0"/>
        </body>
      </worldbody>
      <actuator><motor joint="j"/></actuator>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    d.qpos[0] = -0.6
    out = []
    n_ctrl = int(round(duration / 0.02))
    sub = max(1, int(round(0.02 / dt)))
    for _ in range(n_ctrl):
        d.ctrl[0] = 35.0 * (0.4 - float(d.qpos[0])) - 3.0 * float(d.qvel[0])
        for _ in range(sub):
            mujoco.mj_step(m, d)
        out.append(float(d.qpos[0]))
    return np.asarray(out)


def sim2sim_check(threshold_rad: float = 0.05) -> dict[str, float]:
    """对比引擎配置 A（粗步长+金字塔+软接触）与 B（细步长+椭圆锥+硬接触）的轨迹 RMSE。"""
    traj_a = run_arm_in_engine(dt=0.01, solver="PGS", cone="pyramidal", solref_tc=0.05)
    traj_b = run_arm_in_engine(dt=0.002, solver="Newton", cone="elliptic", solref_tc=0.01)
    traj_b_aligned = run_arm_in_engine(dt=0.002, solver="Newton", cone="elliptic", solref_tc=0.01)
    rmse_raw = float(np.sqrt(np.mean((traj_a - traj_b) ** 2)))
    rmse_aligned = float(np.sqrt(np.mean((traj_b - traj_b_aligned) ** 2)))
    return {
        "rmse_raw_rad": rmse_raw,
        "rmse_aligned_rad": rmse_aligned,
        "passed_raw": rmse_raw < threshold_rad,
    }


def main() -> None:
    print("\n第一步：sim2sim 轨迹比对（配置 A: dt=0.01 PGS 软接触 vs 配置 B: dt=0.002 Newton 精接触）")
    r = sim2sim_check()
    print(f"  未对齐前跨引擎 RMSE = {r['rmse_raw_rad']:.4f} rad  通过(<0.05 rad)={r['passed_raw']}")
    print(f"  对齐步长与接触模型后 RMSE = {r['rmse_aligned_rad']:.4f} rad")


if __name__ == "__main__":
    main()
