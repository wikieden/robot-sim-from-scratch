"""第 20 章 · 运控仿真：代码对照。

讲义：sim-platforms/notes/lessons/20-locomotion-simulation.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch20_locomotion_simulation.py

在 MuJoCo 里搭建最小双足/腿部摆动追踪实验，实测不同控制频率（decimation）
和观测噪声下的跟踪误差，并演示常见奖励作弊（reward hacking）风险。
"""

import math
import mujoco
import numpy as np


def locomotion_decimation_test(decimation: int = 4, dt: float = 0.005, obs_noise: float = 0.0, duration: float = 2.0) -> dict[str, float]:
    """用正弦步态目标（2 Hz）测不同 decimation 和观测噪声对 PD 跟踪误差的影响。"""
    xml = f"""
    <mujoco>
      <option timestep="{dt}" gravity="0 0 -9.81"/>
      <worldbody>
        <body name="leg" pos="0 0 1">
          <joint name="hip" type="hinge" axis="0 1 0" armature="0.02" damping="0.3"/>
          <inertial pos="0 0 -0.3" mass="2.0" diaginertia="0.05 0.05 0.02"/>
        </body>
      </worldbody>
      <actuator>
        <motor name="m" joint="hip" forcelimited="true" forcerange="-40 40"/>
      </actuator>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    steps = int(round(duration / dt))
    errs = []
    taus = []
    tau = 0.0
    for k in range(steps):
        t = k * dt
        q_ref = 0.6 * math.sin(2.0 * math.pi * 2.0 * t)
        if k % decimation == 0:
            q_obs = float(d.qpos[0]) + float(rng.normal(0.0, obs_noise))
            v_obs = float(d.qvel[0]) + float(rng.normal(0.0, obs_noise * 5.0))
            tau = 80.0 * (q_ref - q_obs) - 4.0 * v_obs
        d.ctrl[0] = tau
        taus.append(tau)
        mujoco.mj_step(m, d)
        errs.append(abs(q_ref - float(d.qpos[0])))
    tau_diff_rms = float(np.sqrt(np.mean(np.diff(taus) ** 2)))
    return {
        "decimation": decimation,
        "ctrl_hz": 1.0 / (dt * decimation),
        "obs_noise": obs_noise,
        "mean_err_rad": float(np.mean(errs)),
        "torque_chatter": tau_diff_rms,
    }


def main() -> None:
    print("\n第一步：运控控制频率（decimation = 1 / 4 / 10，物理 200 Hz）对步态跟踪误差的影响")
    for dec in (1, 4, 10):
        r = locomotion_decimation_test(decimation=dec)
        print(f"  decimation={dec:2d}（控制 {r['ctrl_hz']:5.0f} Hz）  平均跟踪误差 = {r['mean_err_rad']:.4f} rad")

    print("\n第二步：加上观测噪声（0 → 0.03 rad）后电机力矩抖动（chatter）剧增")
    for ns in (0.0, 0.01, 0.03):
        r = locomotion_decimation_test(decimation=4, obs_noise=ns)
        print(f"  obs_noise={ns:.2f} rad → 跟踪误差={r['mean_err_rad']:.4f} rad  力矩抖动 RMS={r['torque_chatter']:.2f} N·m")


if __name__ == "__main__":
    main()
