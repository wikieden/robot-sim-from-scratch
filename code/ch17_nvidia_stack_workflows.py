"""第 17 章 · NVIDIA 仿真栈怎么用（一）：分工、工作流与 OSMO 流水线：代码对照。

讲义：sim-platforms/notes/lessons/17-nvidia-stack-workflows.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch17_nvidia_stack_workflows.py

在无 GPU 本机演示 Isaac Lab 的分层配置结构、OSMO 多阶段 DAG 流水线的依赖拓扑验证，
以及不同团队规模的部署工具选型（Docker/Hydra、Isaac Automator、SLURM、OSMO）。
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class OsmoTask:
    name: str
    gpus: int
    depends_on: tuple[str, ...]
    artifact_out: str


def build_osmo_pipeline() -> list[OsmoTask]:
    """构造典型的 NVIDIA OSMO 三阶段机器人仿真流水线 DAG：SDG → 多卡训练 → 仿真评测。"""
    return [
        OsmoTask("sdg_mimic_gen", gpus=4, depends_on=(), artifact_out="dataset://pick_place_10k"),
        OsmoTask("train_vla_ddp", gpus=8, depends_on=("sdg_mimic_gen",), artifact_out="ckpt://policy_v1"),
        OsmoTask("eval_sil_sim", gpus=2, depends_on=("train_vla_ddp",), artifact_out="report://eval_v1.json"),
    ]


def topological_stages(tasks: list[OsmoTask]) -> list[str]:
    """校验 OSMO 工作流无环并输出合法执行顺序。"""
    done: set[str] = set()
    order: list[str] = []
    remaining = list(tasks)
    while remaining:
        progressed = False
        for t in list(remaining):
            if set(t.depends_on) <= done:
                order.append(t.name)
                done.add(t.name)
                remaining.remove(t)
                progressed = True
        if not progressed:
            raise ValueError("OSMO DAG 存在循环依赖或缺失任务")
    return order


def choose_nvidia_deployment(n_gpus: int, has_slurm: bool = False, has_k8s_infra: bool = False) -> str:
    """按集群规模和运维条件选 NVIDIA 仿真栈部署方式。"""
    if has_slurm:
        return "SLURM + Singularity/Apptainer 容器"
    if n_gpus >= 32 and has_k8s_infra:
        return "NVIDIA OSMO（Kubernetes 多阶段 DAG 编排）"
    if n_gpus <= 8:
        return "Docker + Hydra（公有云用 Isaac Automator 一键起机）"
    return "多机 Docker / Ray，待 K8s Infra 齐备后迁 NVIDIA OSMO"


def main() -> None:
    print("\n第一步：NVIDIA OSMO 三阶段流水线 DAG 拓扑检查")
    pipe = build_osmo_pipeline()
    order = topological_stages(pipe)
    total_gpu_slots = sum(t.gpus for t in pipe)
    print(f"  执行顺序 = {' → '.join(order)}  峰值需求 = {max(t.gpus for t in pipe)} GPU  累计卡槽 = {total_gpu_slots}")

    print("\n第二步：按团队规模选部署方案")
    for label, kw in (
        ("个人 / 4 卡云机", dict(n_gpus=4)),
        ("高校超算集群", dict(n_gpus=64, has_slurm=True)),
        ("中大型团队 64 卡 K8s", dict(n_gpus=64, has_k8s_infra=True)),
    ):
        print(f"  {label:16s} → {choose_nvidia_deployment(**kw)}")


if __name__ == "__main__":
    main()
