# 第二期实操挑战 · P7+O6 双臂灵巧手开箱指南

本工程包已集成 **P7 双臂 + O6 灵巧手 MuJoCo 桌面抓取场景**、**成功参考先验轨迹** 与 **Viser 3D 回放查看器**，解压即可直接开展强化学习抗扰动抓取实验。

## 1. 环境安装（推荐 uv）

```bash
uv venv
uv sync --extra sim --extra dev
```

验证环境与全部单元测试（若终端默认 source 了 ROS 环境，请加 `-E`）：

```bash
.venv/bin/python -E -m pytest
```

## 2. 快速预览先验轨迹（Viser 浏览器回放）

**查看成功抓取先验样例（38 s，1141 帧，抬升 +14.5 cm）：**

```bash
.venv/bin/python scripts/replay.py \
  --robot p7_i1_o6_bimanual \
  --episode data/episode_p7_o6_physics_grasp \
  --viewer-config configs/viewer_p7_course.yaml
```

**查看低摩擦打滑失败对照样例（`mu = 0.25`，用于对比）：**

```bash
.venv/bin/python scripts/replay.py \
  --robot p7_i1_o6_bimanual \
  --episode data/episode_p7_o6_slip_fail \
  --viewer-config configs/viewer_p7_course.yaml
```

浏览器打开 `http://localhost:8080`，右侧 `Trajectory Evidence` 面板可实时查看阶段、物体高度增量 `dZ`、双侧接触状态、法向力和跟踪误差，并支持 `Jump to Stage` 一键跳帧。

## 3. 强化学习开发关键入口

| 用途 | 文件路径 | 说明 |
|---|---|---|
| MuJoCo 课程场景加载 | `scripts/generate_p7_o6_episode.py` | `_load_course_model(..., add_grip_pads=True)`：含桌面、自由方块 `course_object`、指腹接触面 |
| 关键姿态先验 | `data/keyposes/p7_o6_pregrasp.json` / `p7_o6_grasp.json` | 26 维关节角，推荐从 `pregrasp` 附近开始每个 RL 回合 |
| 参考轨迹先验 | `data/episode_p7_o6_physics_grasp/telemetry.npz` | 含 `qpos`、`qpos_target`、`object_pose`、`hand_object_contacts`、`hand_normal_force` |
| 物理仿真与接触读取参考 | `scripts/generate_p7_o6_physics_grasp.py` | 参考 `_object_hand_contact` 与 PD + 重力补偿力矩控制循环 |
| 网页拖拽自建关键点（可选） | `scripts/teach_p7_o6_viser.py` | 浏览器直接拖 3D 坐标轴摆姿态、保存关键点并一键仿真 |
