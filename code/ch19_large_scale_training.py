"""第 19 章 · 大规模仿真训练：代码对照。

讲义：sim-platforms/notes/lessons/19-large-scale-training.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch19_large_scale_training.py

算清大规模仿真训练的算力账：给定总环境步数（如 1 亿步）、环境数、decimation、
纯物理步耗时与渲染耗时，算出训练墙钟时间，以及渲染占比何时成为第一瓶颈。
"""


def training_time_budget(
    total_env_steps: int,
    num_envs: int,
    decimation: int = 4,
    phys_ms_per_batch: float = 1.2,
    render_ms_per_batch: float = 0.0,
    policy_ms_per_batch: float = 0.8,
) -> dict[str, float]:
    """估算大规模并行的吞吐（env steps/s）、总墙钟时间（分钟）和渲染耗时占比。"""
    n_iters = total_env_steps / num_envs
    phys_t = decimation * phys_ms_per_batch
    step_ms = phys_t + render_ms_per_batch + policy_ms_per_batch
    env_fps = num_envs / (step_ms / 1000.0)
    total_min = (n_iters * step_ms / 1000.0) / 60.0
    render_share = render_ms_per_batch / step_ms
    return {
        "env_fps": env_fps,
        "total_minutes": total_min,
        "render_share_pct": render_share * 100.0,
        "phys_share_pct": (phys_t / step_ms) * 100.0,
    }


def main() -> None:
    print("\n第一步：1 亿环境步（1e8）在不同并行度与渲染设置下的墙钟时间账")
    scenarios = [
        ("CPU 32 环境（无渲染）", dict(num_envs=32, phys_ms_per_batch=1.0, render_ms_per_batch=0.0, policy_ms_per_batch=0.5)),
        ("GPU 4096 环境（纯本体运控）", dict(num_envs=4096, phys_ms_per_batch=1.2, render_ms_per_batch=0.0, policy_ms_per_batch=0.8)),
        ("GPU 4096 环境（光栅化视觉）", dict(num_envs=4096, phys_ms_per_batch=1.2, render_ms_per_batch=18.0, policy_ms_per_batch=1.5)),
        ("GPU 512 环境（RTX 路径追踪）", dict(num_envs=512, phys_ms_per_batch=0.6, render_ms_per_batch=65.0, policy_ms_per_batch=1.0)),
    ]
    for name, kw in scenarios:
        r = training_time_budget(total_env_steps=100_000_000, **kw)
        print(f"  {name:24s}  FPS={r['env_fps']:10,.0f}  耗时={r['total_minutes']:7.1f} 分钟  渲染占比={r['render_share_pct']:4.1f}%")


if __name__ == "__main__":
    main()
