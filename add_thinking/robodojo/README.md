# RoboDojo 训练轨迹

[robodojo_train_1.txt](robodojo_train_1.txt) 是一个单行 JSON 对象，与 `../robotwin_train_1.txt` 的结构一致：`id`、`task_name`、`source`、`conversations`、`images`。任务为 `build_tower`，`source` 为原轨迹模型 `gt-6.1-sol-zl`。

- 共 212 条消息：1 条 `system`、106 条 `human`、105 条 `gpt`。
- 完整保留原始用户消息、agent 文字、121 次工具调用及其反馈，包括原有报错和截断输出。相邻 assistant 内容合并，相邻工具反馈合并；工具调用采用样例的 `<tool_call>` 格式，反馈作为 `human` 的 `<tool_response>`。
- 41 个 `<image>` 与顶层 `images` 按出现顺序一一对应。图像保存于 `assets/images/`，使用绝对路径；PNG 字节与原始工具返回及源文件完全一致，未缩放，未加入 agent 未查看的图像或重放图像。
- 原始 55 条 reasoning 记录只有加密内容，无可读推理。因此按样例使用空 `<think>`，没有恢复或补写 thinking。
- 系统消息保留源记录的 base/developer 指令；三个实际使用工具的 JSON 声明取自格式样例。它不是恢复出的原始 API system 请求。调用和反馈中的原始 `/workspace/...` 路径保留，不改写成训练文件位置。

源轨迹成功且重放成功：24 次代码执行、1,038 / 1,050 个底层动作。本文件是 agent 与工具的对话训练轨迹，不是逐底层动作的数据集。

[robodojo_train_1.manifest.json](robodojo_train_1.manifest.json) 单独保存来源、校验哈希、统计和消息/图像对应关系；成功验证信息没有额外插入训练对话。训练时只加载 `robodojo_train_1.txt`，不要把 manifest 或脚本当作训练样本。若移动整个目录，需要同步更新 `images` 的绝对路径。

转换脚本只做离线数据转换，不执行轨迹中的命令，也不修改源目录。同路径重复运行允许相同结果，不覆盖不同的已有文件。

```bash
python convert_trajectory.py \
  --episode /path/to/replay_verified_episode \
  --template ../robotwin_train_1.txt \
  --output /path/to/robodojo_train_N.txt
```

校验当前交付文件：

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s . -p 'test_*.py' -v
```

## 补写 thinking

`reconstruct_thinking.py` 使用指定模型 `gt-6.1-sol-a`，一次提交完整 212 条消息和全部 41 张图像，为 105 条 assistant 消息生成简洁的英文决策理由。默认读取本地 Codex 配置中的 Responses 服务地址和鉴权变量，不在脚本或日志中保存密钥，不执行轨迹内的任何工具。

```bash
python reconstruct_thinking.py
```

输出为 `robodojo_train_1_with_thinking.txt`；只替换 `<think>` 内的内容，原文件、动作、反馈、图像及其他字段保持不变。相应 `.manifest.json` 保存模型、来源哈希、调用用量、证据索引和校验结果。`.work/` 保存生成进度和模型返回的标注，成功生成后重复运行不会再次调用模型。

这不是解密或恢复原始思维，而是**模型生成的推理重建标注**。模型虽阅读整条轨迹，但要求每条理由只引用该决策之前已出现的信息；脚本检查证据索引不能指向当前或未来消息。此检查不能证明语义上完全没有后见偏差，训练使用前仍建议抽查。

可用 `--dry-run` 检查请求但不调用模型，或用 `--input`、`--output` 指定其他文件。已有不同内容的输出不会被覆盖。
