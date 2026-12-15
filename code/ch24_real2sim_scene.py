"""第 24 章 · real2sim（二）：场景重建与数字孪生：代码对照。

讲义：sim-platforms/notes/lessons/24-real2sim-scene.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch24_real2sim_scene.py

量化评估一个 real2sim 重建场景的 3D 对齐精度（AABB 3D IoU、物体中心位姿误差），
并按三类开源范式（3DGS 外观型、视频→USD 物理型、Agent 多物理型）做适用性路由。
"""

import numpy as np


def box_3d_iou(center_a: np.ndarray, size_a: np.ndarray, center_b: np.ndarray, size_b: np.ndarray) -> float:
    """计算两个轴对齐 3D 包围盒的交并比（3D IoU），衡量重建几何与真实扫描的重合度。"""
    lo_a, hi_a = center_a - size_a / 2.0, center_a + size_a / 2.0
    lo_b, hi_b = center_b - size_b / 2.0, center_b + size_b / 2.0
    inter_lo = np.maximum(lo_a, lo_b)
    inter_hi = np.minimum(hi_a, hi_b)
    inter_dim = np.maximum(0.0, inter_hi - inter_lo)
    inter_vol = float(np.prod(inter_dim))
    vol_a = float(np.prod(size_a))
    vol_b = float(np.prod(size_b))
    union = vol_a + vol_b - inter_vol
    return inter_vol / union if union > 0 else 0.0


def pick_real2sim_paradigm(need_deformable: bool = False, eval_only: bool = True) -> str:
    """按任务目标在三类 real2sim 开源范式间路由。"""
    if need_deformable:
        return "Agent 多物理 / 软体孪生（如 RoboSimStudio、real2sim-eval + PhysTwin）"
    if eval_only:
        return "3DGS 外观 + 刚体物理混合（如 SimplerEnv、PolaRiS）"
    return "视频 → 可编辑 OpenUSD + 物理编译（如 NVIDIA SimFoundry、Real2Sim-Anything）"


def main() -> None:
    print("\n第一步：重建物体 vs 真实扫描物体的 3D IoU 与位姿误差验收")
    c_real, s_real = np.array([0.40, 0.10, 0.06]), np.array([0.10, 0.10, 0.12])
    for err_cm in (0.5, 2.0, 5.0):
        c_rec = c_real + np.array([err_cm / 100.0, 0.0, 0.0])
        iou = box_3d_iou(c_real, s_real, c_rec, s_real)
        print(f"  重建中心偏移 {err_cm:3.1f} cm → 3D IoU = {iou:.3f}（{'通过' if iou >= 0.7 else '不达标'}）")

    print("\n第二步：按目标选 real2sim 开源技术范式")
    for label, kw in (
        ("刚体策略离线评测", dict(need_deformable=False, eval_only=True)),
        ("重建后批量增广训练（数字表亲）", dict(need_deformable=False, eval_only=False)),
        ("布料/绳子/颗粒多物理重建", dict(need_deformable=True, eval_only=True)),
    ):
        print(f"  {label:18s} → {pick_real2sim_paradigm(**kw)}")


if __name__ == "__main__":
    main()
