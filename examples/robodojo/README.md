# RoboDojo 在线 GRPO（Slime + SGLang）

这是本地 8 卡正式版的源码入口，不是历史日志的软链接。旧采集、入批和启动实现来自 `logs/robodojo_slime_rl_20261204_0847/`，奖励、工具、记忆和划分来自 `markdown/robodojo_rl_design_20261204/`（均相对 linxiao 工作目录）。保留了 12 月 6 日的腕相机 USD 写回和 host 回执检查。旧实验目录仅用于追溯；新任务不读取它的 Python、旧回执、PID、GPU 许可证或生成结果。双卡校准、自动停其他训练和历史失败恢复脚本未作为正式入口迁入。

## 运行

在 Slime checkout 根目录执行；`check` 是默认动作，不访问 GPU，也不启动服务：

```bash
bash examples/robodojo/run.sh check
```

准备新的运行目录（单独的本地路径，Unix socket 路径必须短）。`RD_MODEL` 是带完整权重、tokenizer 和 processor 的 **HF 模型目录**，不是 DCP 根目录；可指向已保存的 SFT `global_step_*/hf_ckpt`。只用选定模型的 tokenizer 编码初始三条 SFT 消息，不继承旧 rollout 或 optimizer：

```bash
export RD_RUN=/mnt/workspace/users/linxiao/logs/rd-rl-v2
export RD_MODEL=/absolute/path/to/global_step_N/hf_ckpt
bash examples/robodojo/run.sh prepare
```

`prepare` 只做 CPU 工作：写 `prepared.json`、按原顺序平衡的训练 prompts、协议以及通过 SHA-256 校验的 787 份只读 skills/lessons。已有目录会被拒绝，不是断点续跑。只有在已独占本机八卡、需要启动正式 RL 时才执行：

```bash
bash examples/robodojo/run.sh train
```

`train` 是前台监督进程，适合交给作业管理器；发现任何 GPU compute PID 会拒绝启动，不接管仿真或 SFT。此 host 启动器针对当前单机八卡、cgroup v1、Isaac/RTX 和挂载命名空间，并非通用多机作业模板。依赖已解包且与本地 Slime 兼容的 SGLang/Megatron 镜像、EmbodiedEvo 及其原生任务/资产、查询工具和隔离解释器。`RD_HOME`、`RD_IMAGE_ROOT`、`RD_NATIVE_TASKS`、`RD_COLLECT_PYTHON` 的本机默认值见 `run.sh`；不要把未打隔离补丁的宿主 shell 替代 `episode_workspace.py`/`policy_tools.py`。

## 训练行为与证据

- `splits/`：514 个训练 layout、50 验证、25 最终测试、86 个独立扩展 layout。按 layout 哈希和 `(env_task, seed)` 检查互斥。每个任务均衡到 114 个入口，共 570 个训练 prompts（不是 570 个唯一 layout）；只有训练表进入 broker。`validation`/`test25` 不在本启动器中自动评测。换含评测来源的新 SFT 基座时，需另行排除已见任务/seed，再报告独立泛化成绩。
- `launch_native.sh`：原生 Slime `train.py`，GRPO；每次采 2 个 layout、各 8 条轨迹，global batch 16；四个 TP2 引擎按槽位均分，同一轨迹固定引擎和权重版本。温度 0.8、top-p 0.95、上下文 131072，285 个 rollout、每 10 个保存一次。启动参数和模型并行配置是 RL 的，不继承 SFT 的 192K/SP8。
- `collect_episode.py` / `slime_robodojo.py`：只监督策略 token；检查图像展开、loss mask、旧 logprob、完整 top-p 候选及权重版本。使用 `examples.robodojo.*` 原生插件名，无需更改 Slime 核心。
- `config/protocol.json` / `online_protocol.py`：有效失败为 0；由宿主确认的成功为 `1 + 0.05 × max(0, 1 − T/120)`。`T` 为模型决策轮数，最多 500，不是原生动作数。边界处先结算已提交的工具操作。未证实的基础设施故障不当作任务失败；可识别故障同布局同 seed 重试，仍失败则剔除组、按同一 layout 补采。混合版本或损坏证据拒绝入批。
- `native-train/eight-card/train.log`、`receipts/`、`native-train/eight-card/update-*-rank*.json`、`native-train/eight-card/checkpoints/` 均在 `$RD_RUN` 下。运行 `bash examples/robodojo/run.sh curve` 可生成 `v1/reward_curve.csv/.png`；横轴是一组八条**完整**轨迹，不是 optimizer step。是否实际更新应看 rank 回执和 checkpoint，不以采样次数代替。

## 回归

在原生 Slime/SGLang 环境中从仓库根执行：

```bash
CUDA_VISIBLE_DEVICES='' python -B -m unittest discover -s examples/robodojo/tests -v
```

测试覆盖奖励、边界收尾、四引擎分发、同布局补采和 sampler → `Sample` → 原生 `BatchBuilder` 的 top-p 回放；不启动 Isaac、Ray 或在线更新。首次使用新模型或换主机时，应另验证真实相机回执、完整组和各 rank 的 optimizer step。
