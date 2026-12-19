# 第三题 · P7 + O6 双臂抗位置扰动抓取

**40 组同种子对比中，纯先验成功 34 组（85%），残差强化学习成功 40 组（100%）。** 成功率提高 15 个百分点。种子 4、9、10、13、28、31 从失败变为成功，其余 34 组均保持成功。

[14 秒并排视频](task3/results/comparison.mp4) · [奖励曲线](task3/results/reward.png) · [逐种子对比](task3/results/comparison.csv) · [三句话思路](task3/思路.txt)

![训练平均奖励及独立评测成功率](task3/results/reward.png)

力控扩展已加入，见下方 [实时仿真与力反馈验证](#力反馈扩展)。

## 复现

增量提交包解压到原始工程根目录，与已有的 `scripts/`、`tests/` 合并。保留原工程的 `packages/linker-robot-assets` 和 `data/episode_p7_o6_physics_grasp`。在含 `pyproject.toml` 的目录执行以下命令，实测环境为 Linux、Python 3.12、MuJoCo 3.11.0。

```bash
uv sync --python 3.12 --frozen --extra sim --extra dev
.venv/bin/python -E -m pytest -q tests/test_p7_o6_residual.py

# 载入交付策略，重新跑 40 组开环与 40 组策略
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E scripts/run_p7_o6_rl.py \
  --policy task3/results/policy.json --out outputs/task3-eval

# 从零开始，依次执行开环基线、训练、评测和配对导出
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E scripts/run_p7_o6_rl.py \
  --train-seed 42 --iterations 24 --eval-count 40 --workers 8 --out outputs/task3
```

训练只需 CPU。可降低 `--workers` 以减少并发量。每次运行请为 `--out` 指定新的或空的目录。随包的 `task3/results/` 保留本次实测结果，重新评测不需要生成视频。

## 力反馈扩展

[实测力曲线](task3/force_eval/force.png) · [14 秒同步对比](task3/force_eval/comparison.mp4) · [原 40 组数据](task3/force_eval/comparison.csv) · [新增 40 组数据](task3/force_holdout/comparison.csv)

从项目根目录启动原生 MuJoCo 实时仿真。

```bash
.venv/bin/python -E scripts/view_p7_o6_force.py --seed 10 --force-target 5
```

按 `1` 看纯先验，按 `2` 看位置策略，按 `3` 看位置策略加力控（默认）。切换模式会以同一初始偏移重新开始。空格暂停或继续，`R` 重置。左上角显示两手原始法向力和屈曲角修正，正值收紧，负值放松。

### 如何闭环

[控制器](scripts/p7_o6_force.py) 与 [实时仿真循环](scripts/p7_o6_residual_env.py) 使用课程模型中手与方块之间的接触。模型没有独立的实体传感器通道。程序通过 `mj_contactForce` 汇总每只手各接触点的法向力，忽略桌面接触。此信号来自仿真，未做真机标定。

- 位置策略仍在回合开始时决策一次，使用原有权重。先验闭合段结束后（回合第 9 秒），当两手法向力均达到 0.2 N 时启用反馈。每次重置清空控制器状态。
- 每 10 个物理子步更新一次力控，使用上一物理步的接触力。各手独立进行 40 ms 低通滤波，再将每手目标力与测量值的误差经 ±0.15 N 死区和 PI 控制器转换为闭合角修正。比例增益为 0.003 rad/N，积分增益为 0.018 rad/(N·s)。
- 每只手的五个屈曲关节共享一个修正量，拇指对掌角和机械臂目标保持不变。修正限幅 ±0.06 rad，变化率限制为 0.18 rad/s，并遵守关节限位。激活后接触减弱会收紧，受力过大会放松。
- 5 N 是调节目标，瞬态可能超过该值。左右手法向力差通过各自跟踪同一目标减小。控制器不单独估计滑移，也不独立调节每根手指。

### 配对评测

固定已训练的策略和物理参数，分别运行纯先验、位置策略、位置策略加力控。先在原评测组的 8 个样本上比较 4、5、6 N，选取 5 N 以兼顾抬升高度和接触力。另测未用于调参的种子 40–79。表中的峰值为各回合左右手全部 30 Hz 记录中的最大单手法向力再取均值。受力差为抬升和保持期间（回合第 11–14 秒）两手法向力差绝对值的平均。

| 评测种子 | 方案 | 抓取成功 | 平均单手峰值 | 平均受力差 | 保持段最低抬升均值 |
| --- | --- | --- | --- | --- | --- |
| 0–39 | 位置策略 | 40/40 | 21.11 N | 3.23 N | 14.14 cm |
| 0–39 | 位置策略加力控 | 40/40 | 12.63 N | 0.51 N | 14.22 cm |
| 40–79 | 位置策略 | 40/40 | 21.16 N | 3.22 N | 14.09 cm |
| 40–79 | 位置策略加力控 | 40/40 | 12.63 N | 0.58 N | 14.14 cm |

纯先验在以上两组分别成功 34/40 和 33/40。力反馈在这 80 组中保持位置策略原有的成功率，降低单手峰值和左右手受力差。结论仅适用于当前桌面平移扰动、物理参数和 30 Hz 采样。

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E scripts/run_p7_o6_rl.py \
  --policy task3/results/policy.json --force-control 5 --eval-start 0 --out outputs/force-eval
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E scripts/run_p7_o6_rl.py \
  --policy task3/results/policy.json --force-control 5 --eval-start 40 --out outputs/force-holdout
```

`--force-control` 在原有对比后追加力控评测。省略此选项可复现原实验。训练曲线对应原位置策略，力反馈层无需重新训练。导出的 `force/telemetry.npz` 含实际关节目标、双手接触力、滤波力 `grip_filtered_n`、修正角 `grip_delta_rad` 和激活标志 `grip_active`。以下命令分别用于回放随包轨迹及重新生成力控对比视频和曲线，渲染依赖见文末。

```bash
.venv/bin/python -E scripts/replay.py --robot p7_i1_o6_bimanual \
  --episode task3/force_eval/force --viewer-config configs/viewer_p7_course.yaml --port 8082
MUJOCO_GL=egl uv run --frozen --extra sim --extra dev \
  --with matplotlib==3.11.2 --with imageio-ffmpeg==0.8.2 \
  python -E scripts/render_p7_o6_rl.py outputs/force-eval --force
```

## 在 Viser 中回放

以下命令分别在两个终端运行。打开 http://localhost:8080 和 http://localhost:8081 即可查看同一初始状态的失败和成功轨迹。

```bash
.venv/bin/python -E scripts/replay.py --robot p7_i1_o6_bimanual \
  --episode task3/results/prior --viewer-config configs/viewer_p7_course.yaml --port 8080
```

```bash
.venv/bin/python -E scripts/replay.py --robot p7_i1_o6_bimanual \
  --episode task3/results/rl --viewer-config configs/viewer_p7_course.yaml --port 8081
```

视频展示修正成功样本中初始平移距离最大的一组，种子 10，X 偏移 +3.65 cm，Y 偏移 −1.46 cm。开环时方块翻倒并留在桌上，策略修正后最后半秒的最低抬升为 13.66 cm。两个 episode 都包含 421 帧，使用相同的仿真时间轴。

## 评测条件与实现

| 项目 | 取值 |
| --- | --- |
| 场景 | 调用原工程的 `_load_course_model(..., add_grip_pads=True)`，方块为 0.25 kg 的自由刚体 |
| 初始扰动 | 每个种子用 NumPy `default_rng` 独立均匀采样 X ±4 cm、Y ±2.5 cm，保持原朝向 |
| 起点 | 参考轨迹第 9 秒，双手分开。此时启动可避免直接在预抓取点随机化造成手指与方块初始重叠 |
| 终点 | 参考轨迹第 23 秒，抬升后的保持段结束 |
| 物理与控制 | 两组沿用成功参考的手指摩擦 1.5、Newton、椭圆摩擦锥、impratio 10、NoSlip 2、每帧 30 子步、900 Hz 力矩 PD 与偏置补偿 |
| 成功判定 | 相对回合第 1 秒落稳高度，最后 0.5 秒的 16 个采样点均抬升至少 0.10 m 且左右手均接触物体 |
| 样本 | 评测种子 0–39。训练主种子 42，采样的环境种子从 100000 起，每次更新 4 对正负探索，共 24 次更新、192 个训练回合 |

[环境与奖励](scripts/p7_o6_residual_env.py) 中的 `reset` 只在初始化时设置自由方块的水平位置，之后始终通过 MuJoCo 接触演化。开环按 30 Hz 原始 `qpos_target` 插值跟踪。策略在重置时观测仿真中的初始位置偏移，每回合只决策一次，后续由关节 PD 跟踪。此实验只验证已知初始位置下的平移鲁棒性，未测试视觉估计误差、旋转扰动或抓取中途的外力。

[策略训练](scripts/run_p7_o6_rl.py) 使用单步情境决策模型和参数空间策略梯度（PGPE）。两个增益从零开始，共享腕部平移量为 `clip(g * offset, -0.035, 0.035)` 米，第一秒平滑加入。双手保留原姿态目标，逆运动学限制每个臂关节相对先验的变化不超过 0.55 rad，手指继续使用先验。每对候选共享一个扰动，用正负探索的回报差估计梯度，探索标准差从 0.435 降至 0.035，学习率从 0.235 降至 0.015。

回报由以下五项相加，最高为 9 分。

- 闭合前的双腕相对方块水平对齐误差均值为 e 米，得分为 `3 exp(−e / 0.020)`。
- 参考时间第 19 至 21 秒的双侧接触帧占比，最高 1 分。
- 最后半秒的最低抬升除以 15 cm，截断到 0 至 1 后乘 2。
- 最后半秒的双侧接触帧占比，最高 1 分。
- 满足成功条件再加 2 分。

[逐回合数据](task3/results/rollouts.csv) 与 [每轮统计](task3/results/training.csv) 保留训练记录。曲线显示每批 8 个回合的平均奖励及最近 5 批移动平均。首批平均为 5.71，末批为 8.82。评测直接使用 [末轮策略](task3/results/policy.json)，不加探索噪声。

## 重新导出图和视频

[渲染脚本](scripts/render_p7_o6_rl.py) 使用 MuJoCo 将真实记录的完整关节与物体状态逐帧渲染为左右同步的 MP4，照明调整仅用于回放。Linux 下默认使用 Noto Sans CJK 字体，也可以通过环境变量 `TASK3_FONT` 指定支持中文的 TTF 或 OTF 文件。以下命令在完成从零训练后运行，需要可用的 EGL 渲染环境，有桌面 OpenGL 时也可省略 `MUJOCO_GL=egl`。

```bash
MUJOCO_GL=egl uv run --frozen --extra sim --extra dev \
  --with matplotlib==3.11.2 --with imageio-ffmpeg==0.8.2 \
  python -E scripts/render_p7_o6_rl.py outputs/task3
```
