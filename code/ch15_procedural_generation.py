"""第 15 章 · 程序化生成：场景、地形、物体与任务：代码对照。

讲义：sim-platforms/notes/lessons/15-procedural-generation.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch15_procedural_generation.py

演示程序化地形课程（平地/斜坡/台阶三档难度）和桌面随机物体摆放 + 物理验收
（不穿模、静置 1 s 位移 < 2 mm、目标在机械臂可达工作空间内）。
"""

import mujoco
import numpy as np


def generate_terrain_grid(kind: str, size: int = 16, difficulty: float = 0.5) -> np.ndarray:
    """生成三类课程地形高度场（米）：slope（斜坡）、stairs（台阶）、rough（碎石）。"""
    xs = np.linspace(0.0, 1.0, size)
    if kind == "slope":
        h = np.tile(xs * 0.4 * difficulty, (size, 1))
    elif kind == "stairs":
        step_h = 0.04 + 0.14 * difficulty
        steps = np.floor(xs * 4.0) * step_h
        h = np.tile(steps, (size, 1))
    elif kind == "rough":
        rng = np.random.default_rng(42)
        h = rng.uniform(0.0, 0.08 * difficulty, size=(size, size))
    else:
        raise ValueError(f"未知地形: {kind}")
    return h


def generate_and_verify_tabletop(n_objects: int = 5, seed: int = 7, table_half: float = 0.35, min_dist: float = 0.11) -> dict[str, object]:
    """随机在桌面摆放 n_objects 个方块，再进 MuJoCo 静置 1 s 验收穿模与稳定性。"""
    rng = np.random.default_rng(seed)
    placed: list[tuple[float, float]] = []
    attempts = 0
    while len(placed) < n_objects and attempts < 500:
        attempts += 1
        x = float(rng.uniform(-table_half, table_half))
        y = float(rng.uniform(-table_half, table_half))
        if all(np.hypot(x - px, y - py) >= min_dist for px, py in placed):
            placed.append((x, y))

    bodies = "".join(
        f'<body name="obj{i}" pos="{x:.3f} {y:.3f} 0.05"><freejoint/><geom type="box" size="0.04 0.04 0.04" mass="0.3"/></body>'
        for i, (x, y) in enumerate(placed)
    )
    xml = f"""
    <mujoco>
      <option timestep="0.002" gravity="0 0 -9.81"/>
      <worldbody>
        <geom type="plane" size="2 2 0.1"/>
        {bodies}
      </worldbody>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    # 先落稳 0.3 s，再检查随后 0.7 s 静置漂移
    for _ in range(150):
        mujoco.mj_step(m, d)
    pos_mid = np.array([d.qpos[i * 7 : i * 7 + 3] for i in range(len(placed))])
    for _ in range(350):
        mujoco.mj_step(m, d)
    pos_end = np.array([d.qpos[i * 7 : i * 7 + 3] for i in range(len(placed))])
    max_drift_mm = float(np.linalg.norm(pos_end - pos_mid, axis=1).max() * 1000.0)
    max_reach = float(np.max([np.hypot(x, y) for x, y in placed]))
    return {
        "placed": len(placed),
        "attempts": attempts,
        "max_drift_mm": max_drift_mm,
        "max_reach_m": max_reach,
        "stable": max_drift_mm < 2.0,
        "reachable": max_reach <= 0.65,
    }


def main() -> None:
    print("\n第一步：三类程序化地形课程（difficulty = 0.2 vs 1.0）")
    for kind in ("slope", "stairs", "rough"):
        h_easy = generate_terrain_grid(kind, difficulty=0.2)
        h_hard = generate_terrain_grid(kind, difficulty=1.0)
        print(f"  {kind:6s}  低难最高={h_easy.max()*100:5.1f} cm  高难最高={h_hard.max()*100:5.1f} cm")

    print("\n第二步：桌面随机生成 5 个物体并送入 MuJoCo 静置物理验收")
    r = generate_and_verify_tabletop(5)
    print(f"  摆放={r['placed']} 个（尝试 {r['attempts']} 次）  静置漂移={r['max_drift_mm']:.3f} mm  稳={r['stable']}  可达={r['reachable']}")


if __name__ == "__main__":
    main()
