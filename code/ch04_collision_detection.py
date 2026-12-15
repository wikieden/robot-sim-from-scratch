"""第 4 章 · 碰撞检测：代码对照。

讲义：sim-platforms/notes/lessons/04-collision-detection.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch04_collision_detection.py

用 NumPy 写 2D 扫掠剪枝（Sweep-and-Prune 宽相）、SAT 与 GJK（窄相）、
高速小球穿模检验（CCD 动机），再对照 MuJoCo 的接触检测与 margin（推测接触）。
"""

import math
import time
import mujoco
import numpy as np


def make_regular_polygon(center: np.ndarray, radius: float, n_verts: int = 5, angle: float = 0.0) -> np.ndarray:
    """生成 2D 正多边形顶点（逆时针）。"""
    angles = angle + np.linspace(0.0, 2.0 * math.pi, n_verts, endpoint=False)
    return center[None, :] + radius * np.stack([np.cos(angles), np.sin(angles)], axis=1)


def compute_aabb(poly: np.ndarray) -> tuple[float, float, float, float]:
    """返回 (xmin, ymin, xmax, ymax)。"""
    lo = poly.min(axis=0)
    hi = poly.max(axis=0)
    return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])


def sweep_and_prune(aabbs: list[tuple[float, float, float, float]]) -> set[tuple[int, int]]:
    """2D 扫掠剪枝（按 x 轴排序后只检查 x 区间重叠的对，再验 y 轴）。"""
    order = sorted(range(len(aabbs)), key=lambda i: aabbs[i][0])
    pairs: set[tuple[int, int]] = set()
    for idx_a in range(len(order)):
        i = order[idx_a]
        xi_min, yi_min, xi_max, yi_max = aabbs[i]
        for idx_b in range(idx_a + 1, len(order)):
            j = order[idx_b]
            xj_min, yj_min, xj_max, yj_max = aabbs[j]
            if xj_min > xi_max:
                break
            if yi_min <= yj_max and yj_min <= yi_max:
                pairs.add((min(i, j), max(i, j)))
    return pairs


def sat_intersect(poly_a: np.ndarray, poly_b: np.ndarray) -> bool:
    """2D 分离轴定理（SAT）：任一条边的法线能分开两凸多边形，就不相交。"""
    for poly in (poly_a, poly_b):
        n = len(poly)
        for i in range(n):
            edge = poly[(i + 1) % n] - poly[i]
            axis = np.array([-edge[1], edge[0]])
            proj_a = poly_a @ axis
            proj_b = poly_b @ axis
            if proj_a.max() < proj_b.min() or proj_b.max() < proj_a.min():
                return False
    return True


def _support(poly_a: np.ndarray, poly_b: np.ndarray, d: np.ndarray) -> np.ndarray:
    pa = poly_a[int(np.argmax(poly_a @ d))]
    pb = poly_b[int(np.argmax(poly_b @ (-d)))]
    return pa - pb


def _triple_cross(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """2D 里的 (a × b) × c = b*(a·c) - a*(b·c)。"""
    return b * float(np.dot(a, c)) - a * float(np.dot(b, c))


def gjk_intersect(poly_a: np.ndarray, poly_b: np.ndarray, max_iter: int = 32) -> bool:
    """2D GJK：判断闵可夫斯基差 A - B 是否包含原点。"""
    d = poly_b.mean(axis=0) - poly_a.mean(axis=0)
    if np.linalg.norm(d) < 1e-12:
        d = np.array([1.0, 0.0])
    simplex = [_support(poly_a, poly_b, d)]
    d = -simplex[0]
    for _ in range(max_iter):
        if np.linalg.norm(d) < 1e-12:
            return True
        a = _support(poly_a, poly_b, d)
        if float(np.dot(a, d)) < 0.0:
            return False
        simplex.append(a)
        if len(simplex) == 2:
            b, a = simplex
            ab = b - a
            ao = -a
            d = _triple_cross(ab, ao, ab)
            if np.linalg.norm(d) < 1e-12:
                return True
        else:
            c, b, a = simplex
            ab, ac, ao = b - a, c - a, -a
            ab_perp = _triple_cross(ac, ab, ab)
            ac_perp = _triple_cross(ab, ac, ac)
            if float(np.dot(ab_perp, ao)) > 0.0:
                simplex = [b, a]
                d = ab_perp
            elif float(np.dot(ac_perp, ao)) > 0.0:
                simplex = [c, a]
                d = ac_perp
            else:
                return True
    return False


def benchmark_broad_narrow(n_polys: int = 200, seed: int = 42) -> dict[str, object]:
    """200 个随机 2D 凸多边形：扫掠剪枝 + GJK / SAT 对照暴力两两检查。"""
    rng = np.random.default_rng(seed)
    polys = [
        make_regular_polygon(rng.uniform(0.0, 30.0, size=2), float(rng.uniform(0.4, 1.0)), int(rng.integers(4, 8)), float(rng.uniform(0, 6.28)))
        for _ in range(n_polys)
    ]
    aabbs = [compute_aabb(p) for p in polys]

    t0 = time.perf_counter()
    cand_pairs = sweep_and_prune(aabbs)
    sap_hits_sat = {pair for pair in cand_pairs if sat_intersect(polys[pair[0]], polys[pair[1]])}
    sap_hits_gjk = {pair for pair in cand_pairs if gjk_intersect(polys[pair[0]], polys[pair[1]])}
    t_sap = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    brute_hits = set()
    for i in range(n_polys):
        for j in range(i + 1, n_polys):
            if sat_intersect(polys[i], polys[j]):
                brute_hits.add((i, j))
    t_brute = (time.perf_counter() - t1) * 1000.0

    return {
        "n_polys": n_polys,
        "total_pairs": n_polys * (n_polys - 1) // 2,
        "candidate_pairs": len(cand_pairs),
        "hits_sat": len(sap_hits_sat),
        "hits_gjk": len(sap_hits_gjk),
        "hits_brute": len(brute_hits),
        "exact_match": sap_hits_sat == sap_hits_gjk == brute_hits,
        "ms_sap": t_sap,
        "ms_brute": t_brute,
    }


def mujoco_margin_and_tunneling(v_down: float = 20.0, dt: float = 0.01, margin: float = 0.0) -> dict[str, float]:
    """MuJoCo 薄板穿模实验：演示高速小球在离散碰撞下穿过薄板，以及 margin 的提前预警。"""
    xml = f"""
    <mujoco>
      <option timestep="{dt}" gravity="0 0 0"/>
      <worldbody>
        <geom name="plate" type="box" pos="0 0 0" size="1 1 0.005" margin="{margin}"/>
        <body name="ball" pos="0 0 0.06">
          <freejoint/>
          <geom name="ball_g" type="sphere" size="0.02" margin="{margin}"/>
        </body>
      </worldbody>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    d.qvel[2] = -v_down
    min_z = float(d.qpos[2])
    max_ncon = 0
    for _ in range(10):
        mujoco.mj_step(m, d)
        min_z = min(min_z, float(d.qpos[2]))
        max_ncon = max(max_ncon, int(d.ncon))
    return {"margin": margin, "final_z": float(d.qpos[2]), "min_z": min_z, "max_ncon": max_ncon, "tunneled": float(d.qpos[2]) < 0.0}


def main() -> None:
    print("\n第一步：200 个随机凸多边形——宽相扫掠剪枝 vs 暴力两两检查")
    b = benchmark_broad_narrow(200)
    print(f"  总对数 = {b['total_pairs']}  宽相候选 = {b['candidate_pairs']}（剪掉 {(1 - b['candidate_pairs']/b['total_pairs'])*100:.1f}%）")
    print(f"  真实碰撞：SAT={b['hits_sat']}  GJK={b['hits_gjk']}  暴力={b['hits_brute']}  完全一致={b['exact_match']}")

    print("\n第二步：薄板穿模（v = 20 m/s, dt = 0.01 s → 每步飞 0.20 m > 板厚 0.01 m）")
    r0 = mujoco_margin_and_tunneling(v_down=20.0, dt=0.01, margin=0.0)
    r1 = mujoco_margin_and_tunneling(v_down=20.0, dt=0.01, margin=0.08)
    print(f"  margin=0.00 m → final_z={r0['final_z']:+.3f} m  max_ncon={r0['max_ncon']}  穿模={r0['tunneled']}")
    print(f"  margin=0.08 m → final_z={r1['final_z']:+.3f} m  max_ncon={r1['max_ncon']}  穿模={r1['tunneled']}")


if __name__ == "__main__":
    main()
