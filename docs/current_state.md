# SIHSP-TT 当前状态

## 双回球

冻结原策略，只训练两个第二拍滑轨补位参数。确定性物理陪练验收中，71001 和 71004 都用同一颗球连续完成两次合法回球，无安全终止；第二次合法落台分别发生在 2.71525 秒和 2.56925 秒。识别到陪练回球前的动作与基线逐帧一致。此结果限于两个固定开发案例，尚未验证更广的来球分布。

模型、配置、训练日志、两例完整轨迹、MuJoCo 场景和校验清单均在 `runs/pace_rail_arrival_head_20261106/`。从项目根目录播放 71001：

```sh
UniLab/.venv/bin/mjpython UniLab/scripts/tools/replay_pace_two_returns.py runs/pace_rail_arrival_head_20261106/evaluation
```

加 `--seed 71004` 播放另一例。播放器读取已保存的轨迹；结果目录由 Git 忽略，目前保存在本机。

## 保留的证据和边界

- 71001 原策略的第二拍问题是滑轨补位不足：同一落台初态下，仅干预滑轨即可完成第二次合法回球。证据在 `runs/pace_rail_landing_20261106/`。正式候选的两例验收没有使用该干预。
- 软回中和旧输出范围内的横向奖励没有解决 71001 的漏球，未采用。局部自碰撞审查确认过 link2/link5 静态重叠，但没有验证在线制动防护；证据在 `runs/preparation_safe_region_20261105/`。
- TN1222 仍是已保存的单球基线，单球证据和模型索引在 `runs/current_evidence/`。双回球候选单独保留，未替代原基线。

未进入 Git 的旧实验和历史文档合并为一份本地归档 `runs/pace_rail_arrival_head_20261106/pre_git_history_20261106.tar.gz`。当前代码以 Git 历史为准。
