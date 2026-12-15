"""第 6 章 · 接触求解器与接触失真：代码对照。

讲义：sim-platforms/notes/lessons/06-contact-solvers.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch06_contact_solvers.py

用 NumPy 写 PGS（投影高斯–赛德尔）解三层方块堆叠的 LCP，观察迭代次数与残差的关系；
再在 MuJoCo 里对比 PGS / CG / Newton 求解器和不同迭代次数下的穿透与抖动。
"""

import mujoco
import numpy as np


def pgs_solve_lcp(A: np.ndarray, b: np.ndarray, iters: int = 20) -> tuple[np.ndarray, float]:
    """用 PGS 解线性互补问题：w = A@x + b >= 0, x >= 0, x^T w = 0。"""
    n = len(b)
    x = np.zeros(n, dtype=float)
    for _ in range(iters):
        for i in range(n):
            sigma = float(A[i, :] @ x) - A[i, i] * x[i]
            x[i] = max(0.0, -(b[i] + sigma) / A[i, i])
    w = A @ x + b
    # 互补残差：max(|min(x_i, w_i)|)
    residual = float(np.max(np.abs(np.minimum(x, w))))
    return x, residual


def stacked_blocks_lcp() -> tuple[np.ndarray, np.ndarray]:
    """构造 3 个垂直叠放 1 kg 方块的法向接触 Delassus 矩阵 A 与自由速度 b（理论接触力 3g, 2g, 1g）。"""
    # 接触 0：地-块1；接触 1：块1-块2；接触 2：块2-块3
    # 逆质量均为 1，单位步长 dt=1，Delassus 矩阵为三对角 [1, -1, 0; -1, 2, -1; 0, -1, 2]
    A = np.array([[1.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]], dtype=float)
    b = np.array([-9.81, 0.0, 0.0], dtype=float)
    return A, b


def mujoco_stack_test(solver: str = "PGS", iterations: int = 50, dt: float = 0.002, n_blocks: int = 4) -> dict[str, float]:
    """MuJoCo 堆叠方块：比较 PGS / CG / Newton 与迭代次数对总高度（穿透）和抖动的影响。"""
    bodies = []
    for i in range(n_blocks):
        z = 0.1 + 0.2 * i
        bodies.append(
            f'<body name="b{i}" pos="0 0 {z:.3f}"><freejoint/><geom type="box" size="0.1 0.1 0.1" mass="1.0"/></body>'
        )
    xml = f"""
    <mujoco>
      <option timestep="{dt}" solver="{solver}" iterations="{iterations}" gravity="0 0 -9.81"/>
      <worldbody>
        <geom type="plane" size="5 5 0.1"/>
        {"".join(bodies)}
      </worldbody>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    steps = int(round(0.5 / dt))
    for _ in range(steps):
        mujoco.mj_step(m, d)
    top_z_ideal = 0.1 + 0.2 * (n_blocks - 1)
    top_z_actual = float(d.qpos[(n_blocks - 1) * 7 + 2])
    sag_mm = (top_z_ideal - top_z_actual) * 1000.0
    max_vel = float(np.max(np.abs(d.qvel)))
    return {"solver": solver, "iterations": iterations, "dt": dt, "sag_mm": sag_mm, "max_vel": max_vel}


def main() -> None:
    print("\n第一步：三层方块 LCP（理论接触力 [29.43, 19.62, 9.81] N），PGS 随迭代次数收敛")
    A, b = stacked_blocks_lcp()
    for it in (1, 3, 10, 30, 100):
        x, res = pgs_solve_lcp(A, b, iters=it)
        print(f"  iters={it:3d}  lambda={np.round(x, 3)}  互补残差={res:.2e}")

    print("\n第二步：MuJoCo 4 层方块堆叠——迭代次数不够导致的下沉（穿透）")
    for it in (2, 5, 20, 100):
        r = mujoco_stack_test(solver="PGS", iterations=it)
        print(f"  PGS iters={it:3d}  顶块下沉={r['sag_mm']:6.2f} mm  残余最大速度={r['max_vel']:.4f} m/s")

    print("\n第三步：同等迭代预算（iters=10）下 PGS vs CG vs Newton")
    for s in ("PGS", "CG", "Newton"):
        r = mujoco_stack_test(solver=s, iterations=10)
        print(f"  {s:6s} iters=10  顶块下沉={r['sag_mm']:6.2f} mm  残余最大速度={r['max_vel']:.4f} m/s")


if __name__ == "__main__":
    main()
