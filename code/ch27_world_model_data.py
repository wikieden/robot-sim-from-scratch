"""第 27 章 · 生成式世界模型数据：仿真之外的第二条合成路线：代码对照。

讲义：sim-platforms/notes/lessons/27-world-model-data.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch27_world_model_data.py

本机玩具闭环（SP-M25）：用少量真机（MuJoCo 推物块）轨迹训一个小动力学世界模型，
批量生成神经轨迹 → 用逆动力学模型（IDM）补动作 → 用物理回放筛掉幻觉 →
扫"生成数据占比 0% → 90%"，观察真机成功率先升后降的拐点。
"""

import numpy as np


def true_step(x: float, u: float) -> float:
    """真机物理（推物块 1D 动力学，带非线性摩擦饱和）：x_{t+1} = 0.85*x + 0.5*tanh(u)。"""
    return 0.85 * x + 0.5 * float(np.tanh(u))


def run_wm_data_experiment(seed: int = 7) -> dict[str, object]:
    """训练玩具世界模型 + IDM，比较不筛选 vs 物理一致性筛选，并扫生成数据占比。"""
    rng = np.random.default_rng(seed)
    # 1. 少量真机专家数据（20 条一步样本，目标把物块推到 x_target = 1.0）
    n_real = 20
    x_real = rng.uniform(-0.8, 0.8, n_real)
    u_real = np.arctanh(np.clip((1.0 - 0.85 * x_real) / 0.5, -0.95, 0.95))
    x_next_real = np.array([true_step(x, u) for x, u in zip(x_real, u_real)])

    # 2. 玩具世界模型（线性近似，会在极端值产生"物理幻觉"）与 IDM（从 x, x' 反推 u）
    X_wm = np.column_stack([x_real, u_real])
    w_wm, *_ = np.linalg.lstsq(X_wm, x_next_real, rcond=None)
    X_idm = np.column_stack([x_real, x_next_real])
    w_idm, *_ = np.linalg.lstsq(X_idm, u_real, rcond=None)

    # 3. 用世界模型生成 200 条合成轨迹，其中 30% 混入物理幻觉（画面乱跳）
    n_syn = 200
    x_syn = rng.uniform(-1.0, 1.0, n_syn)
    u_intent = np.arctanh(np.clip((1.0 - 0.85 * x_syn) / 0.5, -0.95, 0.95))
    x_next_syn = np.column_stack([x_syn, u_intent]) @ w_wm
    halluc_mask = rng.random(n_syn) < 0.30
    x_next_syn[halluc_mask] += rng.normal(0.0, 0.65, int(halluc_mask.sum()))

    # 4. 用 IDM 补动作，再用物理一致性（回放误差 < 0.12）筛掉幻觉
    u_idm = np.column_stack([x_syn, x_next_syn]) @ w_idm
    replay_err = np.array([abs(true_step(x, u) - xn) for x, u, xn in zip(x_syn, u_idm, x_next_syn)])
    kept = replay_err < 0.12

    # 5. 扫"生成数据占比 0% → 90%"，用简单线性策略拟合 u(x) 并在真机上测均方误差
    test_x = np.linspace(-0.9, 0.9, 40)
    ratio_curve = []
    for syn_ratio in (0.0, 0.3, 0.5, 0.7, 0.9):
        if syn_ratio == 0.0:
            xs, us = x_real[:8], u_real[:8]  # 极少真机数据，泛化不足
        else:
            k_syn = int(round(8 * syn_ratio / (1.0 - syn_ratio)))
            idx = np.where(kept)[0][:k_syn] if k_syn <= kept.sum() else np.arange(min(k_syn, n_syn))
            xs = np.concatenate([x_real[:8], x_syn[idx]])
            us = np.concatenate([u_real[:8], u_idm[idx]])
        A = np.column_stack([xs, np.ones_like(xs)])
        w_pol, *_ = np.linalg.lstsq(A, us, rcond=None)
        u_pred = np.column_stack([test_x, np.ones_like(test_x)]) @ w_pol
        x_end = np.array([true_step(x, u) for x, u in zip(test_x, u_pred)])
        sr = float(np.mean(np.abs(x_end - 1.0) < 0.18))
        ratio_curve.append({"syn_ratio": syn_ratio, "real_sr": sr})

    return {
        "raw_halluc_err": float(replay_err.mean()),
        "filtered_err": float(replay_err[kept].mean()),
        "kept_pct": float(kept.mean() * 100.0),
        "ratio_curve": ratio_curve,
    }


def main() -> None:
    print("\n第一步：IDM 补动作 + 物理回放一致性筛选（筛掉 30% 物理幻觉）")
    r = run_wm_data_experiment()
    print(f"  筛选前平均回放误差 = {r['raw_halluc_err']:.3f} → 筛选后 = {r['filtered_err']:.3f}（保留 {r['kept_pct']:.1f}% 干净数据）")

    print("\n第二步：扫生成数据占比（0% → 90%），观察真机成功率拐点")
    for pt in r["ratio_curve"]:
        print(f"  生成占比 {pt['syn_ratio']*100:2.0f}% → 真机成功率 = {pt['real_sr']*100:5.1f}%")


if __name__ == "__main__":
    main()
