"""第 9 章 · 执行器建模：代码对照。

讲义：sim-platforms/notes/lessons/09-actuators.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch09_actuators.py

在 MuJoCo 里演示位置执行器（PD 增益）、力矩上限（forcerange）、反射惯量（armature）
和 1–3 步控制延迟对阶跃响应的影响，再对比显式 PD 与隐式 PD 在大刚度下的稳定性。
"""

from collections import deque
import mujoco
import numpy as np


def mujoco_pd_step_response(
    kp: float = 40.0,
    kv: float = 4.0,
    torque_limit: float = 100.0,
    armature: float = 0.0,
    delay_steps: int = 0,
    dt: float = 0.005,
    duration: float = 1.0,
    target: float = 1.0,
) -> dict[str, float]:
    """单关节摆臂的阶跃响应：测量超调、稳态误差与末态振荡。"""
    xml = f"""
    <mujoco>
      <option timestep="{dt}" gravity="0 0 0"/>
      <worldbody>
        <body name="arm" pos="0 0 0">
          <joint name="j" type="hinge" axis="0 1 0" armature="{armature}" damping="0.05"/>
          <inertial pos="0 0 -0.5" mass="1.0" diaginertia="0.1 0.1 0.1"/>
        </body>
      </worldbody>
      <actuator>
        <motor name="m" joint="j" forcelimited="true" forcerange="{-torque_limit} {torque_limit}"/>
      </actuator>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    buf: deque[float] = deque([0.0] * (delay_steps + 1), maxlen=delay_steps + 1)
    steps = int(round(duration / dt))
    qs = []
    for _ in range(steps):
        tau = kp * (target - float(d.qpos[0])) - kv * float(d.qvel[0])
        buf.append(tau)
        d.ctrl[0] = buf[0]
        mujoco.mj_step(m, d)
        qs.append(float(d.qpos[0]))
    arr = np.asarray(qs)
    overshoot_pct = max(0.0, (float(arr.max()) - target) / target * 100.0)
    tail_std = float(arr[-40:].std())
    return {
        "kp": kp,
        "kv": kv,
        "torque_limit": torque_limit,
        "delay_steps": delay_steps,
        "q_end": float(arr[-1]),
        "overshoot_pct": overshoot_pct,
        "tail_std": tail_std,
    }


def explicit_vs_implicit_pd(kp: float = 2000.0, kv: float = 20.0, inertia: float = 0.2, dt: float = 0.02, steps: int = 100) -> dict[str, float]:
    """大刚度 PD 在粗步长（dt=0.02 s）下：显式 PD 爆炸 vs 隐式 PD 稳定。"""
    # 显式 PD
    q_e, v_e = 0.0, 0.0
    max_e = 0.0
    for _ in range(steps):
        tau = kp * (1.0 - q_e) - kv * v_e
        v_e += dt * (tau / inertia)
        q_e += dt * v_e
        max_e = max(max_e, abs(q_e))
        if max_e > 1e6:
            break
    # 隐式 PD：(I + dt*kv + dt^2*kp) * v_{k+1} = I*v_k + dt*kp*(1 - q_k)
    q_i, v_i = 0.0, 0.0
    max_i = 0.0
    denom = inertia + dt * kv + (dt * dt) * kp
    for _ in range(steps):
        v_i = (inertia * v_i + dt * kp * (1.0 - q_i)) / denom
        q_i += dt * v_i
        max_i = max(max_i, abs(q_i))
    return {"max_explicit": max_e, "max_implicit": max_i, "q_end_implicit": q_i}


def main() -> None:
    print("\n第一步：MuJoCo 单关节 PD 阶跃响应（目标 q = 1.0 rad）")
    r_base = mujoco_pd_step_response(kp=40.0, kv=4.0)
    r_sat = mujoco_pd_step_response(kp=40.0, kv=4.0, torque_limit=3.0)
    r_arm = mujoco_pd_step_response(kp=40.0, kv=4.0, armature=0.5)
    print(f"  基线（kp=40, kv=4）      q_end={r_base['q_end']:.4f}  超调={r_base['overshoot_pct']:5.1f}%  尾段抖动={r_base['tail_std']:.4f}")
    print(f"  力矩上限 3 N·m（饱和）   q_end={r_sat['q_end']:.4f}  超调={r_sat['overshoot_pct']:5.1f}%  尾段抖动={r_sat['tail_std']:.4f}")
    print(f"  加反射惯量 armature=0.5  q_end={r_arm['q_end']:.4f}  超调={r_arm['overshoot_pct']:5.1f}%  尾段抖动={r_arm['tail_std']:.4f}")

    print("\n第二步：指令延迟（0 / 2 / 6 步，每步 5 ms）让原本稳定的 PD 剧烈振荡")
    for d_steps in (0, 2, 6):
        rd = mujoco_pd_step_response(kp=60.0, kv=3.0, delay_steps=d_steps)
        print(f"  延迟 {d_steps*5:2d} ms（{d_steps} 步）  超调={rd['overshoot_pct']:6.1f}%  尾段抖动={rd['tail_std']:.4f}")

    print("\n第三步：高刚度 PD（kp=2000, dt=0.02 s）显式发散 vs 隐式稳定")
    ei = explicit_vs_implicit_pd()
    print(f"  显式 PD max|q| = {ei['max_explicit']:.2e}（炸飞）  隐式 PD max|q| = {ei['max_implicit']:.4f}, q_end = {ei['q_end_implicit']:.4f}")


if __name__ == "__main__":
    main()
