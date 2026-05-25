# IsaacLab DexSuite Revo3 Grasp Task

这是一个基于 Isaac Lab / DexSuite 的 RevoArm + BrainCo Revo3 灵巧手抓取任务工程。当前主要用于训练 Revo3 右手完成 Lift / Reorient 任务，强化学习后端使用 RSL-RL PPO。

## 文件结构

```text
.
├── source/manipulation/
│   ├── pyproject.toml, setup.py
│   │   Isaac Lab extension / Python package 配置。
│   └── manipulation/
│       └── tasks/manager_based/dexsuite/
│           ├── dexsuite_env_cfg.py
│           │   通用 DexSuite manager-based 环境配置，包括场景、观测、奖励、终止条件、command 等基础逻辑。
│           ├── adr_curriculum.py
│           │   ADR / curriculum 相关配置。
│           ├── mdp/
│           │   任务用到的 MDP 函数：观测、奖励、终止条件、command、curriculum 和工具函数。
│           └── config/Revo3/
│               ├── __init__.py
│               │   注册 RevoArm + Revo3 的 Gym task id。
│               ├── dexsuite_revo3_env_cfg.py
│               │   Revo3 专用环境配置：绑定 USD、动作空间、指尖/掌心 link、接触传感器、奖励和 Lift/Reorient 任务变体。
│               └── agents/rsl_rl_ppo_cfg.py
│                   RSL-RL PPO 训练配置，包括网络结构、PPO 超参数、保存间隔和 experiment_name。
├── scripts/
│   ├── rsl_rl/train.py
│   │   RSL-RL 训练入口。
│   ├── rsl_rl/play.py
│   │   加载 checkpoint 进行可视化回放，并导出 JIT / ONNX policy。
│   ├── list_envs.py
│   │   列出已注册环境。
│   ├── random_agent.py
│   │   随机动作调试入口。
│   └── zero_agent.py
│       零动作调试入口。
├── usd/
│   RevoArm / Revo3 / 场景物体的 USD 资产。
├── urdf/
│   机器人、手、物体和 mesh 的 URDF / STL / OBJ 源资产。
├── logs/
│   训练日志、checkpoint、视频和导出的 policy。已被 git ignore。
└── outputs/
    Hydra / Isaac Lab 运行输出。已被 git ignore。
```

## 已注册任务

```text
Isaac-Dexsuite-RevoArm-Revo3-Lift-v0
Isaac-Dexsuite-RevoArm-Revo3-Lift-Play-v0
Isaac-Dexsuite-RevoArm-Revo3-Reorient-v0
Isaac-Dexsuite-RevoArm-Revo3-Reorient-Play-v0
```

## 训练

默认 PPO 配置在：

```text
source/manipulation/manipulation/tasks/manager_based/dexsuite/config/Revo3/agents/rsl_rl_ppo_cfg.py
```

默认 `experiment_name` 是 `dexsuite_revoarm_revo3`，checkpoint 每 250 个 iteration 保存一次。

```bash
python scripts/rsl_rl/train.py \
  --task=Isaac-Dexsuite-RevoArm-Revo3-Lift-v0 \
  --num_envs=4096 \
  --max_iterations=15000 \
  --run_name=revo3_lift
```

如果需要录训练视频：

```bash
python scripts/rsl_rl/train.py \
  --task=Isaac-Dexsuite-RevoArm-Revo3-Lift-v0 \
  --num_envs=4096 \
  --max_iterations=15000 \
  --run_name=revo3_lift_video \
  --video \
  --video_interval=2000 \
  --video_length=200
```

## 断点续训

训练输出目录格式：

```text
logs/rsl_rl/dexsuite_revoarm_revo3/<YYYY-MM-DD_HH-MM-SS>_<run_name>/
```

例如已有 checkpoint：

```text
logs/rsl_rl/dexsuite_revoarm_revo3/2026-05-21_18-25-33_revo3_4096_30k_12h/model_7750.pt
```

从指定 checkpoint 续训：

```bash
python scripts/rsl_rl/train.py \
  --task=Isaac-Dexsuite-RevoArm-Revo3-Lift-v0 \
  --num_envs=4096 \
  --max_iterations=15000 \
  --run_name=revo3_lift_resume \
  --resume \
  --load_run=2026-05-21_18-25-33_revo3_4096_30k_12h \
  --checkpoint=model_7750.pt
```

如果想从某个 run 的最新 checkpoint 续训，可以省略 `--checkpoint`：

```bash
python scripts/rsl_rl/train.py \
  --task=Isaac-Dexsuite-RevoArm-Revo3-Lift-v0 \
  --num_envs=4096 \
  --run_name=revo3_lift_resume_latest \
  --resume \
  --load_run=2026-05-21_18-25-33_revo3_4096_30k_12h
```

## 回放与导出

加载指定 checkpoint 回放：

```bash
python scripts/rsl_rl/play.py \
  --task=Isaac-Dexsuite-RevoArm-Revo3-Lift-Play-v0 \
  --checkpoint=/home/acane/manipulation/logs/rsl_rl/dexsuite_revoarm_revo3/2026-05-21_18-25-33_revo3_4096_30k_12h/model_7750.pt \
  --num_envs=16 \
  --real-time
```

回放时会自动把 policy 导出到 checkpoint 同级目录：

```text
logs/rsl_rl/dexsuite_revoarm_revo3/<run>/exported/policy.pt
logs/rsl_rl/dexsuite_revoarm_revo3/<run>/exported/policy.onnx
```

录制回放视频：

```bash
python scripts/rsl_rl/play.py \
  --task=Isaac-Dexsuite-RevoArm-Revo3-Lift-Play-v0 \
  --checkpoint=/home/acane/manipulation/logs/rsl_rl/dexsuite_revoarm_revo3/2026-05-21_18-25-33_revo3_4096_30k_12h/model_7750.pt \
  --num_envs=16 \
  --real-time \
  --video \
  --video_length=400
```

## 输出路径

```text
logs/rsl_rl/dexsuite_revoarm_revo3/<run>/model_*.pt
logs/rsl_rl/dexsuite_revoarm_revo3/<run>/params/env.yaml
logs/rsl_rl/dexsuite_revoarm_revo3/<run>/params/agent.yaml
logs/rsl_rl/dexsuite_revoarm_revo3/<run>/videos/train/
logs/rsl_rl/dexsuite_revoarm_revo3/<run>/videos/play/
logs/rsl_rl/dexsuite_revoarm_revo3/<run>/exported/
outputs/<YYYY-MM-DD>/<HH-MM-SS>/
```

`logs/` 和 `outputs/` 已经写入 `.gitignore`，训练产生的 checkpoint、视频、Hydra 输出不会默认提交到 git。
