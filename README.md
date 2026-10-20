# SIHSP-TT

Skill-Initialized Hierarchical Self-Play for Two-Robot Table Tennis。

当前工程保留单台 Panthera 的基础 MuJoCo 场景、发球器、物理标定和独立 Ball Predictor。旧乒乓球 PPO 任务、reward、参考挥拍、解析预测器及导轨/转腰/高度预备控制已清理；接下来按 PACE workflow 重新设计策略训练。

## 项目结构

| 路径 | 职责 |
|---|---|
| `assets/` | Panthera URDF 与机器人资源 |
| `UniLab/` | 基础场景、发球采样、空气阻力、独立 MLP 及通用训练框架 |
| `UniSim/` | 仿真器公共接口与后端 |
| `docs/pace_low_evaluation.md` | 当前 Short 分布、物理参数和历史实测记录 |
| `docs/ball_predictor_baseline.md` | 保留 MLP 的输入、标签、成绩与复现方法 |
| `docs/pingpong_master_plan.md` | 长期分层训练规划 |
| `runs/` | 保留模型、数据、配置及历史实验结果 |

UniLab 和 UniSim 已作为源码内置，UniLab 通过相对 editable 依赖引用 `../UniSim`。机器人资源随仓库保留。根目录不再提供旧 `sihsp-tt-core` 控制包。

## 安装

从项目根目录进入 UniLab：

```bash
cd UniLab
uv sync --locked --extra mujoco
```

macOS 原生 MuJoCo 窗口使用 `mjpython`。图形预览需要本地图形环境；独立训练和无窗口验证使用 `python`。通用 UniLab/RSL-RL 框架仍保留，但目前没有注册乒乓球 PPO 任务。

## 查看发球与 MLP 预测

以下命令均在 `UniLab/` 执行。当前 PACE Short 使用 L1 横向扩展分布，初次落台横向覆盖约 ±65 cm：

```bash
uv run --no-sync mjpython scripts/tools/preview_panthera_ball_launcher.py \
  --pace-short --seed 7
```

叠加独立 MLP 的反弹最高点预测：

```bash
uv run --no-sync mjpython scripts/tools/preview_panthera_ball_launcher.py \
  --pace-short --apex-mlp --seed 7
```

默认权重位于 `runs/ball_predictor_20261016/final_baseline/ball_apex_mlp.pt`；模型、数据和运行日志按现有忽略规则保留在本地。MLP 尚未接入策略，其最高点输出不等于完整球路或指定击球点。

无窗口发球验证记录全部随机球及参数角点，输出目录必须是新目录：

```bash
uv run --no-sync python scripts/tools/preview_panthera_ball_launcher.py \
  --pace-short --validate 128 --seed 7 \
  --output-dir ../runs/pace_short_validation_new
```

## 独立训练 Ball Predictor

使用保留整球数据，在新目录复现训练：

```bash
uv run --no-sync python scripts/tools/train_panthera_ball_predictor.py \
  --dataset-dir ../runs/ball_predictor_20261016/final_baseline \
  --output-dir ../runs/ball_predictor_reproduced
```

省略 `--dataset-dir` 会根据当前配置重新采集并训练。模型为 15→128→128→3 MLP；输入 5 帧球心位置，预测首次本方落台后的真实反弹最高点。数据划分、噪声和成绩边界见[独立基线说明](docs/ball_predictor_baseline.md)。

## 验证与历史结果

从 `UniLab/` 执行：

```bash
uv run --no-sync pytest -q tests/tasks/manipulation/table_tennis
UNILAB_LOCAL_UNISIM="$(cd ../UniSim && pwd)" UV_NO_SYNC=1 make check
UNILAB_LOCAL_UNISIM="$(cd ../UniSim && pwd)" UV_NO_SYNC=1 make test
```

历史策略 checkpoint 和实验结果继续保留在 `runs/`，其训练配置不代表当前可用任务。旧策略播放、回球评估和准备控制入口已移除；重放旧代码需恢复清理前的本地快照或对应 Git 版本。清理后的验证以[基线文档](docs/ball_predictor_baseline.md#验证边界)记录为准。
