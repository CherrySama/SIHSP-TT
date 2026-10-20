# Ball Predictor 最终独立基线

目前仅保留原始位置输入的 **15 → 128 → 128 → 3 MLP**，共 18,947 个参数。
独立监督训练，尚未接入 PPO。2026-10-16 基础工程清理后，旧乒乓球 PPO、reward、解析预测器和全部预备控制已移除；保留本模型的数据、权重、训练和预览，发球分布及物理参数不变。

## 输入、标签与训练

- 输入为连续 5 帧球心三维位置，50 Hz、跨度 80 ms，按从旧到新展开为 15 维。
- 标签为本方首次真实落台后、自由飞行阶段的反弹最高点三维位置。由 MuJoCo 轨迹计算，旧解析预测器不提供标签。
- 归一化只拟合干净训练窗口；输出为米制坐标，损失为普通坐标 MSE。
- 每轮、每球采样噪声标准差 σ ∼ Uniform(0, 5 mm)，各帧各轴独立高斯噪声。先对整球轨迹加噪，再切窗口，重叠窗口共享观测。
- 固定 5 mm 验证噪声，按所有预测时刻的整球等权三维 RMSE 选权重；不加权早期窗口。
- Adam，学习率 0.0005，batch 1024，最多 300 轮，patience 25，最小改进 0.01 mm。最终第 249 轮最佳，共训练 274 轮。
- 训练/验证各 4096/512 球，种子 30007/40007；确认集 1024 球，种子 70007。另保留 16 个固定边界球，仅作诊断。
- 模型种子 61016；训练增强种子 62016 + epoch；验证噪声种子 72016；确认噪声种子 92016。

配置唯一入口为 `UniLab/src/unilab/conf/predictor/ball_apex.yaml`。
训练、验证、确认数据按整球分离，复用时检查文件哈希、轨迹 ID、初始状态、数量及种子。
边界球沿用原采集种子 50008，其角色是固定已知诊断，并非独立随机确认集。

## 保留成绩与选择边界

下表来自已使用的 70007 确认集，单位为 cm，误差定义为整球等权三维 RMSE。

| 观测噪声 σ | 所有预测时刻 | 80 ms 首次预测 |
| --- | ---: | ---: |
| 0 mm | 0.93 | 1.55 |
| 1 mm | 1.19 | 2.01 |
| 5 mm | 3.73 | 6.33 |
| 20 mm | 13.25 | 20.67 |

20 mm 为压力测试，不是本模型的匹配训练噪声范围。
这些结果只适用于当前发球分布、物理模型及理想采样加高斯噪声，尚不代表视觉测量或真实机器人表现。

清理时在已使用的 100007 轨迹上，等权汇总 0/1/5 mm 的总体及 80 ms RMSE：
128×128 均衡版综合分 3.172 cm，64×64 均衡版 3.227 cm。
128×128 在本次单种子诊断中略好，因此保留；该差距不证明它在所有条件下都更优。
70007 与 100007 均已参与既有结果分析，本次清理和重新评估不是新的独立测试。
选择依据只保留精简指标，不再保留废弃候选模型。

## 文件与复现

唯一结果目录为 `runs/ball_predictor_20261016/final_baseline/`：

- `ball_apex_mlp.pt`：模型维度、权重、归一化参数及实际训练配置。
- `run_config.json`、`training_history.json`、`training.log`：本次复现配置与训练记录。
- `trajectories.jsonl.gz`、`dataset_manifest.json`：整球数据、分组、采集物理参数、原始采集源码哈希。原始采集配置与实际保留模型配置分别记录。
- `evaluation.json`、四份 `test_predictions_*m.npz`：该模型的指标和逐窗口预测。
- `selection_provenance.json`：精简保留依据。
- `source_snapshot/`：清理后的必要源码快照及哈希，仍需本仓库的仿真依赖和资源。
- `verification/`：逐值权重复现证明和检查记录。

从 `UniLab/` 执行，用保留数据重新训练到一个新目录：

```bash
uv run --no-sync python scripts/tools/train_panthera_ball_predictor.py \
  --dataset-dir ../runs/ball_predictor_20261016/final_baseline \
  --output-dir ../runs/ball_predictor_reproduced
```

预览真实球路、MLP 预测最高点与实际最高点：

```bash
uv run --no-sync mjpython scripts/tools/preview_panthera_ball_launcher.py \
  --pace-short --apex-mlp --seed 7
```

省略 `--dataset-dir` 会根据当前配置重新采集并训练；`--pilot` 可单独自检小规模流水线。
输出目录须不存在。复用旧确认集的重训结果仍不能称为新独立测试。

本次精简入口复现了原保留模型的全部 9 个状态张量，逐值相同。
检查点文件哈希因元数据整理而变化，权重未变化。
加载使用 `apex_predictor.load_apex_model(path)`，从检查点自身读取模型尺寸。

## 验证边界

### 基础工程清理后的验证（2026-10-20 完成复核）

本轮将来球判定与旧回球状态机分离，独立 MLP 继续使用 MuJoCo 真实轨迹标签。旧乒乓球 PPO/reward、解析预测、参考挥拍和预备控制的实现、注册、配置及专用测试已按确认范围移除；基础关节控制、通用训练框架及历史实验结果保留。

- 清理前后逐球比较 146 球（128 个随机球、16 个参数角点、2 个无效球）：144 球合法且具有完整最高点标签；全部保留的轨迹、落点、最高点字段及 MLP 首次预测逐值一致。只移除了旧解析预测的诊断字段。
- 场景、机器人资源、发球/MLP 配置及最终基线数据、权重等 58 个受保护文件 SHA256 均不变。
- 从 `UniLab/` 执行 `UNILAB_LOCAL_UNISIM=/Users/mikeho/Desktop/projects/SIHSP-TT/UniSim UV_NO_SYNC=1 make check`：通过。403 个文件的格式检查、143 个源码文件的 Mypy 和测试静态检查通过；Pyright 为 0 错误、1 项可选 Drake 未安装的警告。
- 同样环境变量下 `make test`：**1591 passed、29 skipped、594 deselected、0 failed**。这是完整非慢测试，未代表所有慢测试通过。测试数减少来自已批准移除的旧功能及其专用测试，未新增跳过规则或放宽验收阈值。
- 播放器相关 84 项测试（含显式慢测试）、文档相关 19 项测试通过；Sphinx 正文构建通过。
- `uv lock --check --offline` 通过；移除根目录旧控制包及孤立锁文件后，当前依赖入口为 `UniLab/pyproject.toml` 和 `UniLab/uv.lock`。
- `uv run --no-sync python scripts/tools/train_panthera_ball_predictor.py --pilot --output-dir ../runs/ball_predictor_20261016/baseline_reset/pilot`：采集 128/32/32 球及 16 个角点、30 轮训练、保存、逐值一致加载与评估全部完成。这只验证流水线，不替换最终模型或作为其新成绩。新采集源码快照已包含 `feed_events.py`；历史基线快照保持原样。

清理前可恢复快照位于 `.git/codex-backups/pace-baseline-20261016T150914Z/working-code.tar.gz`，同目录保留原差异、清单和逐球比较。完整检查日志及比较摘要位于 `runs/ball_predictor_20261016/baseline_reset/`。下方回归数字均属于清理前版本。

### 历史：2026-10-16 旧训练代码提交前回归

本轮修复不改变独立 MLP 的结构、输入、标签、数据和权重。旧解析预测的最高点测试改用现有公开接口，保留物理断言；旧固定挥拍样例只校准末端腰部偏移，未放宽成功或运动验收。策略加载的类型标注/父类签名、两处格式及一项无用导入也已修复。发球与解析模型的当前参数见 [PACE 物理及历史记录](pace_low_evaluation.md)。

在补齐项目注册的 Allegro 资源后，以最终代码完整重跑：

- `UNILAB_LOCAL_UNISIM=/Users/mikeho/Desktop/projects/SIHSP-TT/UniSim UV_NO_SYNC=1 make check`：通过。Ruff、432 个文件的格式检查、Mypy 155 个源码文件、测试静态检查均通过；Pyright 为 0 错误、1 项未安装可选 Drake 的警告。
- 同样环境变量下 `make test`：**1768 passed、29 skipped、596 deselected、0 failed**。跳过与取消选择沿用原测试配置，没有新增跳过规则；这项结果覆盖非慢测，不包含被排除的慢测。
- `uv run --no-sync pytest -q ../tests`：根目录 **31 passed**。
- 固定挥拍末端偏移 0.038/0.040/0.042 rad 的相邻诊断均满足原全部断言，过网净空分别约 4.77/4.93/5.09 cm。

所有命令从 `UniLab/` 执行。缺少本地 Allegro 网格时，使用 `uv run --no-sync unilab-pull-assets --robot allegro_hand` 预取项目资源；下载的网格仍被 Git 忽略。

用户确认后进一步精简了三处测试代码，净减少 63 行：准备动作辅助代码不再生成无人读取的轨迹/耗时等诊断字段；MLP 保留公共模型加载一致性测试，删除另一处重复的手工保存加载；删除一项相同配置、相同输入自比较的奖励测试。其余断言、随机样本量和默认测试范围不变。测试数由精简前 1769 项通过减少为 1768 项通过，仅对应删除该自比较测试；四个受影响测试文件的 55 项测试也全部通过。

该版本完整日志在 `runs/ball_predictor_20261016/commit_readiness/test_cleanup_non_slow.log`，静态检查日志在同目录 `test_cleanup_check.log`。精简前完整回归保存在 `full_non_slow_final.log` 和 `check.log`，相邻动作诊断为 `witness_neighborhood.json`。首轮因下载中断留下缺失网格而失败的日志单独保留，不与最终通过记录混算。下述数字及 `final_baseline/verification/` 是更早清理时的历史证据。

### 清理时的历史检查

预测器核心检查与完整仓库检查记录放在 `verification/`。
仓库清理前已有 7 项失败：2 项资源缺失、5 项旧解析预测/物理验收失败。
本次保留这些测试，不修改其阈值；它们与本预测器清理分别记录。

清理后：预测器 11 项测试全部通过，Ruff 通过，mypy 检查 155 个源码文件通过。
完整非慢测为 1762 通过、7 失败、29 跳过，失败清单与清理前逐项相同。
测试数量减少来自移除废弃对照专用测试。
全仓库另有既有格式问题（horizontal_policy/return）、pyright 11 项错误及 1 项警告、
测试 lint 的 1 项未用导入；均未为本次清理修改。完整检查尚非全绿，详情见 verification/summary.json。
