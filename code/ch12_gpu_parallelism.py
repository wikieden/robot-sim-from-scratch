"""第 12 章 · GPU 并行：代码对照。

讲义：sim-platforms/notes/lessons/12-gpu-parallelism.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch12_gpu_parallelism.py

对比 AoS（数组的结构）与 SoA（结构的数组）批量推进吞吐，演示接触分支发散（warp divergence）
如何拖慢整批速度，并用 MuJoCo 内置 mujoco.rollout 测本机 CPU 多线程吞吐随环境数的变化。
"""

import time
import mujoco
from mujoco import rollout
import numpy as np


def aos_vs_soa_benchmark(n_envs: int = 4096, steps: int = 100) -> dict[str, float]:
    """比较 Python 逐环境循环（AoS 思维）与 NumPy 批量连续内存（SoA 思维）的吞吐差。"""
    dt = 0.01
    # AoS：每个环境一个 dict，逐个推进（只跑前 256 个再折算，避免太慢）
    sub_n = 256
    envs = [{"th": 0.5, "om": 0.0} for _ in range(sub_n)]
    t0 = time.perf_counter()
    for _ in range(steps):
        for e in envs:
            e["om"] += dt * (-9.81 * np.sin(e["th"]))
            e["th"] += dt * e["om"]
    t_aos_ms = (time.perf_counter() - t0) * 1000.0 * (n_envs / sub_n)

    # SoA：所有环境的 th 排成一条连续数组，om 排成另一条
    th = np.full(n_envs, 0.5, dtype=np.float32)
    om = np.zeros(n_envs, dtype=np.float32)
    t1 = time.perf_counter()
    for _ in range(steps):
        om += dt * (-9.81 * np.sin(th))
        th += dt * om
    t_soa_ms = (time.perf_counter() - t1) * 1000.0

    return {
        "n_envs": n_envs,
        "steps": steps,
        "aos_ms": t_aos_ms,
        "soa_ms": t_soa_ms,
        "speedup": t_aos_ms / max(t_soa_ms, 1e-6),
        "soa_steps_per_sec": (n_envs * steps) / (t_soa_ms / 1000.0),
    }


def warp_divergence_efficiency(contact_prob: float, warp_size: int = 32, cost_no_contact: float = 1.0, cost_contact: float = 10.0) -> dict[str, float]:
    """估算 GPU 锁步执行（SIMT，每 warp 32 线程）下接触分支发散的有效利用率。"""
    # 只要一个 warp 里至少有 1 个环境发生接触，整组 32 个线程都要等最慢的那个算完接触
    p_any_contact = 1.0 - (1.0 - contact_prob) ** warp_size
    avg_work = (1.0 - contact_prob) * cost_no_contact + contact_prob * cost_contact
    warp_time = (1.0 - p_any_contact) * cost_no_contact + p_any_contact * cost_contact
    return {
        "contact_prob": contact_prob,
        "p_any_contact_in_warp": p_any_contact,
        "efficiency": avg_work / warp_time,
    }


def mujoco_rollout_scaling(env_counts: tuple[int, ...] = (1, 16, 64, 256), nstep: int = 50) -> list[dict[str, float]]:
    """用 MuJoCo 内置 mujoco.rollout 测不同环境数下的总步/秒吞吐。"""
    xml = """
    <mujoco>
      <option timestep="0.002"/>
      <worldbody>
        <geom type="plane" size="2 2 0.1"/>
        <body name="box" pos="0 0 0.5"><freejoint/><geom type="box" size="0.1 0.1 0.1"/></body>
      </worldbody>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    state0 = np.zeros(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS))
    mujoco.mj_getState(m, d, state0, mujoco.mjtState.mjSTATE_FULLPHYSICS)

    results = []
    pool = [mujoco.MjData(m) for _ in range(4)]
    for n_envs in env_counts:
        init = np.tile(state0, (n_envs, 1))
        ctrl = np.zeros((n_envs, nstep, m.nu))
        t0 = time.perf_counter()
        rollout.rollout(m, pool, init, ctrl)
        elapsed = time.perf_counter() - t0
        results.append({"n_envs": n_envs, "elapsed_ms": elapsed * 1000.0, "steps_per_sec": (n_envs * nstep) / elapsed})
    return results


def main() -> None:
    print("\n第一步：4096 个环境推进 100 步——AoS 逐个算 vs SoA 连续向量化")
    b = aos_vs_soa_benchmark(4096, 100)
    print(f"  AoS 估算耗时 = {b['aos_ms']:.1f} ms  SoA 耗时 = {b['soa_ms']:.2f} ms  加速比 = {b['speedup']:.0f}×")
    print(f"  SoA 吞吐 = {b['soa_steps_per_sec']/1e6:.2f} M 步/秒")

    print("\n第二步：GPU 32 线程锁步（SIMT）下的接触分支发散（接触开销 = 非接触 10×）")
    for p in (0.01, 0.05, 0.20, 0.80):
        w = warp_divergence_efficiency(p)
        print(f"  单环境接触率 {p*100:4.0f}% → 整 warp 触发接触概率 {w['p_any_contact_in_warp']*100:5.1f}% → 有效算力利用率 {w['efficiency']*100:4.1f}%")

    print("\n第三步：本机 MuJoCo mujoco.rollout 批量吞吐（每环境 50 步）")
    for r in mujoco_rollout_scaling((1, 16, 64, 256), nstep=50):
        print(f"  n_envs={r['n_envs']:3d}  耗时={r['elapsed_ms']:6.2f} ms  吞吐={r['steps_per_sec']/1e3:7.1f} k 步/秒")


if __name__ == "__main__":
    main()
