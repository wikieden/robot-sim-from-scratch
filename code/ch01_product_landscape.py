"""讲义：第 1 章 业内仿真产品全景。

运行：uv run python ch01_product_landscape.py

两件事：
1. 把第 1 章的"产品卡片"写成数据（每条事实都来自 materials/docs/ 里的官方文档，核对日期 2026-12-14），
   用一个筛选函数演示"先按任务和硬约束缩小候选"——和动画 01-product-map.html 用同一份规则。
2. 用 MuJoCo 跑一个最小例子（方块落地），体会"物理引擎"这一层在做什么。
"""

from __future__ import annotations

import time
from dataclasses import dataclass

CHECKED = "2026-12-14"

# 四层：物理引擎 → 仿真平台 → 学习框架 → 任务与基准（第一步）
LAYERS = ("engine", "platform", "framework", "benchmark")
LAYER_ZH = {"engine": "物理引擎", "platform": "仿真平台", "framework": "学习框架", "benchmark": "任务与基准"}

# 擅长的任务类型（只写官方文档里写明的用途）
TASKS = ("locomotion", "manipulation", "deformable", "navigation", "driving", "ros_integration")
TASK_ZH = {
    "locomotion": "运控",
    "manipulation": "操作",
    "deformable": "柔体 / 布料 / 颗粒",
    "navigation": "导航",
    "driving": "自动驾驶",
    "ros_integration": "ROS 2 系统集成",
}


@dataclass(frozen=True)
class Product:
    name: str
    layer: str  # LAYERS 之一，按它主要提供的东西归层
    maintainer: str
    license: str
    engine: str  # 用什么物理引擎；文档没写的写"文档未写"
    gpu_parallel: bool | None  # True：文档写明 GPU 并行；False：文档写明不支持或只有 CPU；None：文档没写
    ros2: bool | None  # True：官方文档里有 ROS 2 桥接 / 集成；None：文档没写
    maintained: bool  # False：官方 README 写明不再维护
    tasks: tuple[str, ...]
    source: str  # 依据的文件（相对 materials/docs/）


PRODUCTS: tuple[Product, ...] = (
    Product("MuJoCo", "engine", "Google DeepMind", "Apache-2.0", "自研（MuJoCo）", None, None, True,
            ("locomotion", "manipulation"), "mujoco/doc/overview.rst L4-L13"),
    Product("MuJoCo Warp", "engine", "NVIDIA + Google DeepMind", "Apache-2.0", "MuJoCo（Warp 实现）", True, None, True,
            ("locomotion", "manipulation"), "mujoco/doc/mjwarp/index.rst L12-L17"),
    Product("MuJoCo Playground", "framework", "Google DeepMind（MuJoCo 团队）", "Apache-2.0", "MuJoCo / MuJoCo Warp",
            True, None, True, ("locomotion", "manipulation"), "mujoco-playground/README.md"),
    Product("Brax", "engine", "Google", "Apache-2.0", "自研（JAX）", True, None, False,
            ("locomotion",), "brax/README.md（README 写明不再维护，继任者 MuJoCo Warp）"),
    Product("Isaac Sim", "platform", "NVIDIA", "Apache-2.0（仓库内软件）", "PhysX（GPU 加速）", True, True, True,
            ("manipulation", "navigation", "ros_integration"), "isaacsim/README.md L12-L24"),
    Product("Isaac Lab", "framework", "Isaac Lab Project Developers（NVIDIA 主导）", "BSD-3-Clause",
            "PhysX / Newton / OvPhysX 三种后端", True, None, True,
            ("locomotion", "manipulation", "deformable", "navigation"),
            "isaaclab/docs/source/concepts/physics_backends.rst；Isaac Lab 论文 §6"),
    Product("Newton", "engine", "Linux Foundation 项目（Disney Research、Google DeepMind、NVIDIA 发起）",
            "Apache-2.0", "多求解器（MuJoCo Warp、Kamino、VBD、MPM、XPBD……）", True, None, True,
            ("locomotion", "manipulation", "deformable"), "newton/README.md L1-L35"),
    Product("Genesis World", "platform", "Genesis-Embodied-AI（Genesis AI 支持）", "Apache-2.0",
            "自研多物理（Rigid、FEM、MPM、PBD / SPH……）", True, None, True,
            ("locomotion", "manipulation", "deformable"), "genesis/README.md L20-L45"),
    Product("SAPIEN", "engine", "Hillbot Inc. / UCSD SU Lab", "Apache-2.0", "自研（SAPIEN）", None, None, True,
            ("manipulation",), "sapien/readme.md"),
    Product("ManiSkill 3", "framework", "mani-skill 组织", "Apache-2.0", "SAPIEN", True, None, True,
            ("manipulation",), "maniskill/README.md"),
    Product("robosuite", "framework", "Stanford SVL + UT RPL（ARISE Initiative）", "MIT", "MuJoCo", None, None, True,
            ("manipulation",), "robosuite/README.md"),
    Product("RoboCasa", "benchmark", "RoboCasa Team", "MIT", "MuJoCo（建在 robosuite 上）", None, None, True,
            ("manipulation",), "robocasa/README.md；RoboCasa 论文 L158"),
    Product("RoboTwin 2.0", "benchmark", "RoboTwin-Platform", "MIT", "SAPIEN（scripts/requirements.txt 固定 sapien==3.0.0b1）",
            None, None, True, ("manipulation",), "robotwin/README.md；robotwin/scripts/requirements.txt；RoboTwin 2.0 论文"),
    Product("RoboDojo", "benchmark", "RoboDojo-Benchmark", "MIT", "Isaac Sim + Isaac Lab（PhysX）", True, None, True,
            ("manipulation",), "robodojo/README.md；RoboDojo 论文 §4.1 L612-L620（异构并行仿真）"),
    Product("PyBullet", "engine", "Bullet Physics", "zlib", "Bullet", None, None, True,
            ("locomotion", "manipulation"), "pybullet/README.md"),
    Product("Gazebo Sim", "platform", "gazebosim 社区", "Apache-2.0", "插件化：DART / Bullet / TPE", None, True, True,
            ("navigation", "ros_integration"), "gz-sim/README.md；gazebo/jetty/comparison.md L245-L258"),
    Product("Habitat-Sim", "platform", "Meta", "MIT", "Bullet", None, None, False,
            ("navigation",), "habitat-sim/README.md L2（v0.3.4 之后不再官方维护）"),
    Product("CARLA", "platform", "Computer Vision Center（CVC）", "MIT", "Unreal Engine（UE5.8 / UE4.26 两条线）",
            None, None, True, ("driving",), "carla/README.md"),
)


def by_name(name: str) -> Product:
    for p in PRODUCTS:
        if p.name == name:
            return p
    raise KeyError(name)


def layer_count() -> dict[str, int]:
    """第一步：每一层有几个产品。"""
    out = {k: 0 for k in LAYERS}
    for p in PRODUCTS:
        out[p.layer] += 1
    return out


def shortlist(task: str, need_gpu: bool = False, need_ros2: bool = False, maintained_only: bool = True) -> list[str]:
    """按任务和硬约束缩小候选（第七步 / 动画）。

    规则：任务必须在产品的 tasks 里；need_gpu 要求文档写明 GPU 并行（None 不算）；
    need_ros2 要求文档写明 ROS 2 集成；maintained_only 去掉 README 写明不再维护的。
    这只是"先缩小范围"，真正怎么选在第 13 章。
    """
    if task not in TASKS:
        raise ValueError(f"task 必须是 {TASKS} 之一")
    out = []
    for p in PRODUCTS:
        if task not in p.tasks:
            continue
        if need_gpu and p.gpu_parallel is not True:
            continue
        if need_ros2 and p.ros2 is not True:
            continue
        if maintained_only and not p.maintained:
            continue
        out.append(p.name)
    return out


def unmaintained() -> list[str]:
    return [p.name for p in PRODUCTS if not p.maintained]


DROP_XML = """
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <geom type="plane" size="1 1 0.1"/>
    <body pos="0 0 1">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""


def mujoco_drop(steps: int = 1000) -> dict[str, float]:
    """第二步：最小的 MuJoCo 例子。方块从 1 m 落下，2 s 后应停在地面上（中心高 0.1 m）。"""
    import mujoco

    m = mujoco.MjModel.from_xml_string(DROP_XML)
    d = mujoco.MjData(m)
    t0 = time.perf_counter()
    for _ in range(steps):
        mujoco.mj_step(m, d)
    dt = time.perf_counter() - t0
    return {
        "version": mujoco.__version__,
        "timestep": float(m.opt.timestep),
        "sim_seconds": steps * float(m.opt.timestep),
        "z": float(d.qpos[2]),
        "ncon": int(d.ncon),
        "steps_per_sec": steps / dt,
    }


def main() -> None:
    print(f"第一步 · 四层（产品事实核对日期 {CHECKED}）")
    for k, n in layer_count().items():
        names = [p.name for p in PRODUCTS if p.layer == k]
        print(f"  {LAYER_ZH[k]:<6} {n} 个：{'、'.join(names)}")

    print("\n第二步 · MuJoCo 最小例子：方块从 1 m 落下")
    r = mujoco_drop()
    print(f"  MuJoCo {r['version']}，步长 {r['timestep']} s，跑了 {r['sim_seconds']:.1f} s 仿真时间")
    print(f"  方块中心高度 {r['z']:.4f} m（边长 0.2 m，落稳应是 0.1），接触点 {r['ncon']} 个")
    print(f"  这台机器单线程约 {r['steps_per_sec']:,.0f} 步/秒（模型极小，换成人形会慢很多）")

    print("\n第七步 · 先按任务和硬约束缩小候选")
    cases = [
        ("locomotion", True, False, "腿足运控，要 GPU 并行"),
        ("manipulation", True, False, "操作，要 GPU 并行"),
        ("deformable", False, False, "柔体 / 布料 / 颗粒"),
        ("navigation", False, True, "导航，要接 ROS 2"),
        ("driving", False, False, "自动驾驶"),
    ]
    for task, gpu, ros2, zh in cases:
        print(f"  {zh:<18} → {'、'.join(shortlist(task, gpu, ros2))}")
    print(f"\n  README 写明不再维护的：{'、'.join(unmaintained())}")


if __name__ == "__main__":
    main()
