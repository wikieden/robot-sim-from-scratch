"""第 18 章 · NVIDIA 仿真栈怎么用（二）：经验与坑：代码对照。

讲义：sim-platforms/notes/lessons/18-nvidia-stack-pitfalls.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch18_nvidia_stack_pitfalls.py

把 Isaac Lab 排障文档里的常见大坑量化成可校验的检查函数：
GPU 接触缓冲区容量估算、关节顺序跨后端重排（PhysX ↔ Newton/MuJoCo）与步长-迭代匹配诊断。
"""

import numpy as np


def estimate_physx_gpu_buffers(num_envs: int, contacts_per_env: int = 64, safety: float = 2.0) -> dict[str, int]:
    """估算 PhysxCfg 所需的 GPU 接触缓冲区上限，防 num_envs 拉大时 buffer overflow。"""
    raw_contacts = int(num_envs * contacts_per_env * safety)
    # 向上取整到 2 的幂次（PhysX 推荐习惯）
    pow2 = 1 << (raw_contacts - 1).bit_length()
    return {
        "num_envs": num_envs,
        "gpu_max_rigid_contact_count": max(2**20, pow2),
        "gpu_max_rigid_patch_count": max(5 * 2**15, pow2 // 16),
    }


def remap_joint_vector(vec: np.ndarray, src_order: list[str], dst_order: list[str]) -> np.ndarray:
    """PhysX（BFS 关节序）与 MuJoCo / Newton（DFS 关节序）切换时的关节重排映射。"""
    idx = [src_order.index(name) for name in dst_order]
    return vec[idx]


def diagnose_sim_bug(symptom: str) -> str:
    """按 Isaac Lab troubleshooting 排查顺序给出第一检查项。"""
    table = {
        "buffer_overflow": "调大 PhysxCfg.gpu_max_rigid_contact_count 与 gpu_found_lost_pairs_capacity",
        "policy_flips_on_newton": "核对 PhysX(BFS) 与 MuJoCo/Newton(DFS) 的关节索引顺序映射",
        "fps_drops_10x": "检查是否误用逐环境 CameraCfg 而非 TiledCameraCfg，以及 render_interval 是否等于 decimation",
        "nan_explosion": "检查初始摆放是否穿模、关节刚度/dt 是否过大、惯量对角元是否过小",
    }
    return table[symptom]


def main() -> None:
    print("\n第一步：环境数从 512 拉到 4096 时的 PhysX GPU 接触缓冲区估算")
    for n in (512, 2048, 4096):
        b = estimate_physx_gpu_buffers(n)
        print(f"  num_envs={n:4d} → gpu_max_rigid_contact_count = {b['gpu_max_rigid_contact_count']:,}")

    print("\n第二步：PhysX（BFS 广度优先）→ MuJoCo（DFS 深度优先）关节顺序重排")
    bfs = ["FL_hip", "FR_hip", "FL_thigh", "FR_thigh"]
    dfs = ["FL_hip", "FL_thigh", "FR_hip", "FR_thigh"]
    q_physx = np.array([0.1, -0.1, 0.8, 0.7])
    q_mj = remap_joint_vector(q_physx, bfs, dfs)
    print(f"  PhysX 序 {bfs} → {q_physx.tolist()}")
    print(f"  MuJoCo序 {dfs} → {q_mj.tolist()}")


if __name__ == "__main__":
    main()
