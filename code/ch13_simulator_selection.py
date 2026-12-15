"""第 13 章 · 选型：对比表与按任务决策树：代码对照。

讲义：sim-platforms/notes/lessons/13-simulator-selection.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch13_simulator_selection.py

实现基于任务需求、硬件条件（有无 CUDA）、多物理/渲染/ROS 2 约束的决策树，
并输出双引擎推荐（主训练引擎 + sim2sim 校验引擎）。
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class SelectionResult:
    primary: str
    secondary_sim2sim: str | None
    reason: str


def recommend_simulator(
    task: str,
    has_cuda: bool = True,
    need_photoreal: bool = False,
    need_ros2: bool = False,
    need_deformable: bool = False,
) -> SelectionResult:
    """按任务与硬约束推荐主仿真器与 sim2sim 交叉验证引擎。"""
    if task == "driving":
        return SelectionResult("CARLA", None, "城市交通、传感与驾驶规则现成")
    if task == "navigation":
        if need_ros2:
            return SelectionResult("Isaac Sim" if has_cuda and need_photoreal else "Gazebo Sim", None, "ROS 2 Nav2 生态直连")
        return SelectionResult("Isaac Lab" if has_cuda else "Gazebo Sim", None, "Habitat-Sim 已停维护，新项目优先 Isaac Lab / Gazebo")
    if need_deformable:
        if has_cuda:
            return SelectionResult("Isaac Lab (Newton 后端: VBD/MPM)", "Genesis World", "GPU 原生多物理，支持刚柔耦合")
        return SelectionResult("MuJoCo (flexcomp)", None, "无 CUDA 时用 MuJoCo CPU 轻量柔体原型")
    if task == "locomotion":
        if not has_cuda:
            return SelectionResult("MuJoCo 4.1", None, "CPU 极快且物理透明，适合算法调试与小规模验证")
        return SelectionResult("Isaac Lab (PhysX / Newton)", "MuJoCo 4.1", "GPU 4096 并行训练 + MuJoCo sim2sim 筛引擎毛病")
    if task == "manipulation":
        if not has_cuda:
            return SelectionResult("MuJoCo 4.1 / robosuite", None, "无 CUDA 下的经典操作基线")
        if need_photoreal:
            return SelectionResult("Isaac Lab (Isaac Sim RTX)", "MuJoCo 4.1", "RTX 渲染 + 平铺相机 + Mimic 数据增殖")
        return SelectionResult("ManiSkill 3 (SAPIEN) / Isaac Lab", "MuJoCo 4.1", "GPU 异构并行高吞吐操作训练")
    raise ValueError(f"未知任务: {task}")


def main() -> None:
    print("\n第一步：常见六类任务的决策树推荐（主引擎 + sim2sim 校验引擎）")
    cases = [
        ("四足/人形运控（有 GPU）", dict(task="locomotion", has_cuda=True)),
        ("桌面视觉抓取（有 GPU + 照片级渲染）", dict(task="manipulation", has_cuda=True, need_photoreal=True)),
        ("叠衣服/铲沙子（柔体 + GPU）", dict(task="manipulation", has_cuda=True, need_deformable=True)),
        ("室内移动导航 + ROS 2（无重渲染）", dict(task="navigation", has_cuda=False, need_ros2=True)),
        ("Mac 本机运控原型（无 CUDA）", dict(task="locomotion", has_cuda=False)),
        ("自动驾驶", dict(task="driving", has_cuda=True)),
    ]
    for name, kw in cases:
        r = recommend_simulator(**kw)
        sec = f" + 校验: {r.secondary_sim2sim}" if r.secondary_sim2sim else ""
        print(f"  {name:26s} → 主选: {r.primary}{sec}")


if __name__ == "__main__":
    main()
