"""第 8 章 · 柔体、布料与颗粒（微观物理）：代码对照。

讲义：sim-platforms/notes/lessons/08-deformables-and-mpm.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch08_deformables_and_mpm.py

用 NumPy 写最小版 2D 质点弹簧布料下落与最小版 2D MLS-MPM 弹性颗粒团下落，
再对照 MuJoCo 的弹性柔体（flexcomp）网格仿真。
"""

import mujoco
import numpy as np


def simulate_mass_spring_cloth(nx: int = 5, ny: int = 5, rest_len: float = 0.1, k: float = 200.0, damping: float = 2.0, dt: float = 0.002, steps: int = 250) -> dict[str, float]:
    """2D 质点弹簧布料：顶边两角固定，观察重力下垂与最大伸长率。"""
    n = nx * ny
    pos = np.zeros((n, 2), dtype=float)
    for iy in range(ny):
        for ix in range(nx):
            pos[iy * nx + ix] = [ix * rest_len, (ny - 1 - iy) * rest_len]
    vel = np.zeros_like(pos)
    pinned = {0, nx - 1}

    springs: list[tuple[int, int, float]] = []
    for iy in range(ny):
        for ix in range(nx):
            i = iy * nx + ix
            if ix + 1 < nx:
                springs.append((i, i + 1, rest_len))
            if iy + 1 < ny:
                springs.append((i, i + nx, rest_len))
            if ix + 1 < nx and iy + 1 < ny:
                springs.append((i, i + nx + 1, rest_len * np.sqrt(2.0)))
                springs.append((i + 1, i + nx, rest_len * np.sqrt(2.0)))

    for _ in range(steps):
        forces = np.zeros_like(pos)
        forces[:, 1] = -0.1 * 9.81
        for i, j, l0 in springs:
            d = pos[j] - pos[i]
            dist = float(np.linalg.norm(d))
            if dist < 1e-12:
                continue
            n_vec = d / dist
            f_s = k * (dist - l0) * n_vec + damping * float(np.dot(vel[j] - vel[i], n_vec)) * n_vec
            forces[i] += f_s
            forces[j] -= f_s
        for idx in range(n):
            if idx in pinned:
                continue
            vel[idx] += dt * (forces[idx] / 0.1)
            pos[idx] += dt * vel[idx]

    bottom_mid = (ny - 1) * nx + nx // 2
    max_stretch = max(abs(float(np.linalg.norm(pos[j] - pos[i])) - l0) / l0 for i, j, l0 in springs)
    return {"n_nodes": n, "n_springs": len(springs), "bottom_mid_y": float(pos[bottom_mid, 1]), "max_stretch_pct": max_stretch * 100.0}


def simulate_mpm_2d(n_particles: int = 64, grid_n: int = 16, dt: float = 2e-3, steps: int = 120) -> dict[str, float]:
    """最小版 2D 物质点法（MPM）：P2G（粒子到网格）→ 网格受力与边界 → G2P（网格回粒子）。"""
    rng = np.random.default_rng(7)
    x = np.column_stack([rng.uniform(0.35, 0.65, n_particles), rng.uniform(0.45, 0.75, n_particles)])
    v = np.zeros_like(x)
    dx = 1.0 / grid_n
    inv_dx = float(grid_n)
    p_mass = 1.0
    init_y_mean = float(x[:, 1].mean())

    for _ in range(steps):
        grid_v = np.zeros((grid_n, grid_n, 2), dtype=float)
        grid_m = np.zeros((grid_n, grid_n), dtype=float)
        # 1. P2G：把粒子质量和动量按二次 B 样条权重散射到周围 3×3 网格节点
        for p in range(n_particles):
            base = (x[p] * inv_dx - 0.5).astype(int)
            fx = x[p] * inv_dx - base
            w = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1.0) ** 2, 0.5 * (fx - 0.5) ** 2]
            for i in range(3):
                for j in range(3):
                    gi, gj = base[0] + i, base[1] + j
                    if 0 <= gi < grid_n and 0 <= gj < grid_n:
                        weight = w[i][0] * w[j][1]
                        grid_m[gi, gj] += weight * p_mass
                        grid_v[gi, gj] += weight * p_mass * v[p]
        # 2. 网格更新：动量转速度 + 重力 + 四周碰撞边界
        mask = grid_m > 0
        grid_v[mask] /= grid_m[mask, None]
        grid_v[mask, 1] -= dt * 9.81
        for i in range(grid_n):
            for j in range(grid_n):
                if i < 2 and grid_v[i, j, 0] < 0:
                    grid_v[i, j, 0] = 0.0
                if i > grid_n - 3 and grid_v[i, j, 0] > 0:
                    grid_v[i, j, 0] = 0.0
                if j < 2 and grid_v[i, j, 1] < 0:
                    grid_v[i, j, 1] = 0.0
                    grid_v[i, j, 0] *= 0.6  # 地面摩擦
        # 3. G2P：从 3×3 网格插值回粒子速度并推进粒子位置
        for p in range(n_particles):
            base = (x[p] * inv_dx - 0.5).astype(int)
            fx = x[p] * inv_dx - base
            w = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1.0) ** 2, 0.5 * (fx - 0.5) ** 2]
            new_v = np.zeros(2)
            for i in range(3):
                for j in range(3):
                    gi, gj = base[0] + i, base[1] + j
                    if 0 <= gi < grid_n and 0 <= gj < grid_n:
                        new_v += (w[i][0] * w[j][1]) * grid_v[gi, gj]
            v[p] = new_v
            x[p] = np.clip(x[p] + dt * v[p], 2 * dx, 1.0 - 2 * dx)

    return {"n_particles": n_particles, "init_y": init_y_mean, "final_y": float(x[:, 1].mean()), "min_y": float(x[:, 1].min())}


def mujoco_flexcomp_cloth() -> dict[str, float]:
    """MuJoCo 4.1 内置 <flexcomp> 2D 柔体布片下落到地面。"""
    xml = """
    <mujoco>
      <option timestep="0.002" gravity="0 0 -9.81"/>
      <worldbody>
        <geom type="plane" size="2 2 0.1"/>
        <flexcomp name="cloth" type="grid" count="4 4 1" spacing="0.1 0.1 0.1"
                  pos="0 0 0.4" mass="0.2">
          <contact condim="3" solref="0.01 1"/>
          <edge equality="true" solref="0.01 1"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    z0 = float(d.xpos[1:, 2].mean())
    for _ in range(300):
        mujoco.mj_step(m, d)
    z_end = float(d.xpos[1:, 2].mean())
    return {"n_flexvert": int(m.nflexvert), "z0": z0, "z_end": z_end}


def main() -> None:
    print("\n第一步：2D 质点弹簧布料（5×5 节点，顶角固定，0.5 s 下垂）")
    c = simulate_mass_spring_cloth()
    print(f"  节点={c['n_nodes']}  弹簧={c['n_springs']}  底边中点 y={c['bottom_mid_y']:.3f} m  最大伸长={c['max_stretch_pct']:.1f}%")

    print("\n第二步：最小版 2D MPM 颗粒团（64 粒子，16×16 背景网格，P2G → 网格 → G2P）")
    mpm = simulate_mpm_2d()
    print(f"  初始平均高度 = {mpm['init_y']:.3f}  落稳后平均高度 = {mpm['final_y']:.3f}  最低粒子 y = {mpm['min_y']:.3f}")

    print("\n第三步：MuJoCo 4.1 <flexcomp> 柔体布片下落")
    mf = mujoco_flexcomp_cloth()
    print(f"  柔体顶点数 = {mf['n_flexvert']}  初始高度 = {mf['z0']:.3f} m  0.6 s 后平均高度 = {mf['z_end']:.3f} m")


if __name__ == "__main__":
    main()
