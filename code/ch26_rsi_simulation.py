"""第 26 章 · RSI 里的仿真：代码对照。

讲义：sim-platforms/notes/lessons/26-rsi-simulation.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch26_rsi_simulation.py

演示递归自改进（RSI）最小仿真闭环：自动生成任务 → 在仿真里迭代筛选更优策略 →
搬到隐藏的"真机"参数上，测量仿真增益搬到真机还剩多少（增益保持率）。
"""

import numpy as np


def eval_controller(gain: float, damping_env: float, delay_bias: float = 0.0) -> float:
    """返回控制器在给定环境参数下的得分（0–100）。"""
    # 理想增益随环境阻尼与延迟偏移
    opt_gain = 10.0 + 4.0 * damping_env - 8.0 * delay_bias
    err = abs(gain - opt_gain)
    return float(max(0.0, 100.0 - 12.0 * err))


def rsi_sim_loop(sim_delay_bias: float = 0.0, real_delay_bias: float = 0.35, rounds: int = 5) -> dict[str, float]:
    """在仿真里做 5 轮候选生成 + 择优保留，最后核验真机增益保持率。"""
    rng = np.random.default_rng(12)
    cur_gain = 6.0
    sim_init = eval_controller(cur_gain, 1.0, sim_delay_bias)
    real_init = eval_controller(cur_gain, 1.0, real_delay_bias)

    for _ in range(rounds):
        cands = cur_gain + rng.normal(0.0, 2.0, size=8)
        best = max(cands, key=lambda g: eval_controller(g, 1.0, sim_delay_bias))
        if eval_controller(best, 1.0, sim_delay_bias) > eval_controller(cur_gain, 1.0, sim_delay_bias):
            cur_gain = float(best)

    sim_end = eval_controller(cur_gain, 1.0, sim_delay_bias)
    real_end = eval_controller(cur_gain, 1.0, real_delay_bias)
    sim_gain = sim_end - sim_init
    real_gain = real_end - real_init
    retention = real_gain / sim_gain if sim_gain > 1e-6 else 0.0
    return {
        "sim_init": sim_init,
        "sim_end": sim_end,
        "real_init": real_init,
        "real_end": real_end,
        "sim_gain": sim_gain,
        "real_gain": real_gain,
        "retention_pct": retention * 100.0,
    }


def main() -> None:
    print("\n第一步：RSI 仿真自改进闭环——仿真有偏差 vs 校准后仿真的真机增益保持率")
    r_biased = rsi_sim_loop(sim_delay_bias=0.0, real_delay_bias=0.35)
    r_calib = rsi_sim_loop(sim_delay_bias=0.30, real_delay_bias=0.35)
    print(f"  未校准仿真：仿真涨 +{r_biased['sim_gain']:4.1f} → 真机涨 {r_biased['real_gain']:+5.1f}（保持率 {r_biased['retention_pct']:5.1f}%）")
    print(f"  校准后仿真：仿真涨 +{r_calib['sim_gain']:4.1f} → 真机涨 {r_calib['real_gain']:+5.1f}（保持率 {r_calib['retention_pct']:5.1f}%）")


if __name__ == "__main__":
    main()
