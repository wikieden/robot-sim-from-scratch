"""第 10 章 · 传感器与渲染：代码对照。

讲义：sim-platforms/notes/lessons/10-sensors-and-rendering.md
运行：cd sim-platforms/solutions/chapter-code && uv run python ch10_sensors_and_rendering.py

用 MuJoCo 离屏渲染同一场景的 RGB 与深度图并测每帧耗时，
模拟深度相机的反光空洞与距离噪声，并给 IMU 加上白噪声与零偏游走。
"""

import time
import mujoco
import numpy as np


SCENE_XML = """
<mujoco>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1"/>
    <camera name="front" pos="0.8 0.0 0.6" xyaxes="0 1 0 -0.5 0 0.866"/>
    <geom type="plane" size="2 2 0.1" rgba="0.85 0.85 0.85 1"/>
    <body name="box" pos="0 0 0.2">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.1" rgba="0.2 0.5 0.9 1"/>
      <site name="imu_site" pos="0 0 0"/>
    </body>
  </worldbody>
  <sensor>
    <accelerometer name="acc" site="imu_site"/>
    <gyro name="gyro" site="imu_site"/>
  </sensor>
</mujoco>
"""


def mujoco_render_rgbd(width: int = 32, height: int = 32, n_frames: int = 5) -> dict[str, float]:
    """用 MuJoCo 内置 mj_ray 光线投射生成深度图（无头环境零 OpenGL 依赖），对比物理与渲染耗时。"""
    m = mujoco.MjModel.from_xml_string(SCENE_XML)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    t0 = time.perf_counter()
    for _ in range(1000):
        mujoco.mj_step(m, d)
    phys_ms = (time.perf_counter() - t0) * 1000.0 / 1000.0

    cam_pos = np.array([0.8, 0.0, 0.6], dtype=float)
    forward = np.array([-0.8, 0.0, -0.45], dtype=float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)

    us = np.linspace(-0.5, 0.5, width)
    vs = np.linspace(0.5, -0.5, height)
    geomid = np.zeros(1, dtype=np.int32)
    depth = np.zeros((height, width), dtype=float)

    t1 = time.perf_counter()
    for _ in range(n_frames):
        for r_idx, v in enumerate(vs):
            for c_idx, u in enumerate(us):
                vec = forward + u * right + v * up
                vec /= np.linalg.norm(vec)
                dist = mujoco.mj_ray(m, d, cam_pos, vec, None, 1, -1, geomid)
                depth[r_idx, c_idx] = dist if dist > 0 else 5.0
    rgb_ms = (time.perf_counter() - t1) * 1000.0 / n_frames

    return {
        "width": width,
        "height": height,
        "phys_ms": phys_ms,
        "rgb_ms": rgb_ms,
        "render_to_phys_ratio": rgb_ms / max(phys_ms, 1e-6),
        "rgb_mean": float(np.clip(255.0 * (1.0 - depth / 5.0), 0, 255).mean()),
        "depth_min": float(depth.min()),
        "depth_max": float(depth.max()),
    }


def simulate_depth_artifacts(clean_depth: np.ndarray, noise_coef: float = 0.005, dropout_prob: float = 0.05, seed: int = 0) -> dict[str, float]:
    """给理想深度图加真实双目/ToF 相机常见的二次方距离噪声（sigma ~ z^2）与反光空洞（NaN/0）。"""
    rng = np.random.default_rng(seed)
    sigma = noise_coef * (clean_depth ** 2)
    noisy = clean_depth + rng.normal(0.0, sigma)
    dropout = rng.random(clean_depth.shape) < dropout_prob
    noisy[dropout] = 0.0
    valid = ~dropout
    rmse = float(np.sqrt(np.mean((noisy[valid] - clean_depth[valid]) ** 2)))
    return {"dropout_pct": float(dropout.mean() * 100.0), "valid_rmse_mm": rmse * 1000.0}


def simulate_imu_drift(duration: float = 10.0, dt: float = 0.01, white_std: float = 0.02, bias_rw_std: float = 0.005, seed: int = 1) -> dict[str, float]:
    """静止 IMU：白噪声 + 随机游走零偏，积分两次得到位置漂移。"""
    rng = np.random.default_rng(seed)
    steps = int(round(duration / dt))
    bias = 0.0
    vel = 0.0
    pos = 0.0
    readings = []
    for _ in range(steps):
        bias += rng.normal(0.0, bias_rw_std * np.sqrt(dt))
        acc_meas = bias + rng.normal(0.0, white_std)
        readings.append(acc_meas)
        vel += acc_meas * dt
        pos += vel * dt
    return {"final_bias": bias, "drift_pos_m": abs(pos), "meas_std": float(np.std(readings))}


def main() -> None:
    print("\n第一步：MuJoCo 光线投射（mj_ray）深度渲染 vs 纯物理步耗时（32×32）")
    r = mujoco_render_rgbd(32, 32, n_frames=5)
    print(f"  纯物理一步 = {r['phys_ms']:.4f} ms  渲染一帧 RGB = {r['rgb_ms']:.2f} ms（渲染比物理慢 {r['render_to_phys_ratio']:.0f}×）")
    print(f"  RGB 均值 = {r['rgb_mean']:.1f}  深度范围 = [{r['depth_min']:.2f}, {r['depth_max']:.2f}] m")

    print("\n第二步：理想深度图加上真实距离噪声（sigma ∝ z^2）与 5% 反光空洞")
    clean = np.full((64, 64), 1.5)
    da = simulate_depth_artifacts(clean)
    print(f"  1.5 m 处有效像素 RMSE = {da['valid_rmse_mm']:.2f} mm  空洞比例 = {da['dropout_pct']:.1f}%")

    print("\n第三步：静止 IMU 零偏游走两次积分的位置漂移（10 s）")
    imu = simulate_imu_drift()
    print(f"  10 s 后零偏 = {imu['final_bias']:+.4f} m/s^2  纯积分位置漂移 = {imu['drift_pos_m']:.3f} m")


if __name__ == "__main__":
    main()
