"""第 25 章 · 仿真评测可信度：代码对照。

讲义：sim-platforms/notes/lessons/25-eval-credibility.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch25_eval_credibility.py

实现 SIMPLER / PolaRiS / Veo 评测报告里检验仿真裁判可信度的三大核心指标：
Pearson 相关系数 r、Spearman 秩相关 ρ，以及平均最大排名违背度 MMRV。
"""

import numpy as np


def pearson_r(sim: np.ndarray, real: np.ndarray) -> float:
    """线性相关系数 r。"""
    return float(np.corrcoef(sim, real)[0, 1])


def spearman_rho(sim: np.ndarray, real: np.ndarray) -> float:
    """秩相关系数 ρ（只看排名顺不顺，不在乎绝对值差多少）。"""
    r_sim = np.argsort(np.argsort(sim)).astype(float)
    r_real = np.argsort(np.argsort(real)).astype(float)
    return float(np.corrcoef(r_sim, r_real)[0, 1])


def mmrv(sim: np.ndarray, real: np.ndarray) -> float:
    """Mean Maximum Rank Violation（SIMPLER §IV 定义）：越接近 0 排名越可信。"""
    n = len(sim)
    viols = []
    for i in range(n):
        max_v = 0.0
        for j in range(n):
            if (sim[i] < sim[j] and real[i] > real[j]) or (sim[i] > sim[j] and real[i] < real[j]):
                max_v = max(max_v, abs(float(real[i] - real[j])))
        viols.append(max_v)
    return float(np.mean(viols))


def main() -> None:
    real_sr = np.array([0.15, 0.30, 0.45, 0.60, 0.72, 0.85])
    # 裁判 A：绝对值全偏高 +12%，但排名完全正确（好裁判！）
    sim_good = np.clip(real_sr + 0.12, 0.0, 1.0)
    # 裁判 B：平均值和真机接近，但把最好的两个策略和差策略排反了（坏裁判！）
    sim_bad = np.array([0.40, 0.55, 0.50, 0.62, 0.48, 0.58])

    print("\n第一步：对比好裁判（整体偏高但排序对）vs 坏裁判（均值准但排序乱）")
    for name, s in (("好裁判（排序全对，绝对值偏高+12%）", sim_good), ("坏裁判（均值接近，排序颠倒）     ", sim_bad)):
        print(f"  {name}  Pearson r={pearson_r(s, real_sr):+.3f}  Spearman ρ={spearman_rho(s, real_sr):+.3f}  MMRV={mmrv(s, real_sr):.3f}")


if __name__ == "__main__":
    main()
