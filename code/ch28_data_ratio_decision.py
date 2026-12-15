"""第 28 章 · 真机 / 仿真 / 世界模型数据各占多少（总监视角）：代码对照。

讲义：sim-platforms/notes/lessons/28-sim-data-decision.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch28_data_ratio_decision.py

把总监视角的"物理精度需求 × 视觉场景多样性需求"二维决策模型代码化，
输出五类典型任务的真机 / 物理仿真 / 世界模型数据配比建议与最小仿真团队编制。
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class DataMixPlan:
    task: str
    real_pct: int
    physics_sim_pct: int
    world_model_pct: int
    min_sim_team: str
    note: str


PLANS: list[DataMixPlan] = [
    DataMixPlan("腿足 / 人形运控", 5, 95, 0, "1–2 人（运控兼任）", "物理仿真绝对主力，少量真机做辨识与验收"),
    DataMixPlan("刚性桌面抓取", 35, 45, 20, "2–3 人（资产+管线）", "物理仿真出几何动作，世界模型补视觉长尾"),
    DataMixPlan("灵巧手精细操作", 65, 25, 10, "3–5 人（需接触标定）", "点接触失真重，真机遥操/力触觉仍是主力"),
    DataMixPlan("柔性布料 / 颗粒", 55, 25, 20, "3–5 人（Newton/MPM）", "柔体仿真贵且难校，仿真+世界模型辅助扩样"),
    DataMixPlan("开放场景导航 (VLN)", 20, 40, 40, "2–3 人（重建+评测）", "视觉多样性最重要，3DGS/世界模型性价比极高"),
]


def plan_for(task_keyword: str) -> DataMixPlan:
    for p in PLANS:
        if task_keyword in p.task:
            return p
    raise ValueError(f"未找到任务: {task_keyword}")


def main() -> None:
    print("\n第一步：五类具身任务的 真机 / 物理仿真 / 世界模型 数据配比建议（总监决策表）")
    for p in PLANS:
        assert p.real_pct + p.physics_sim_pct + p.world_model_pct == 100
        print(
            f"  {p.task:14s}  真机 {p.real_pct:2d}% | 物理仿真 {p.physics_sim_pct:2d}% | 世界模型 {p.world_model_pct:2d}%  "
            f"团队: {p.min_sim_team}"
        )


if __name__ == "__main__":
    main()
