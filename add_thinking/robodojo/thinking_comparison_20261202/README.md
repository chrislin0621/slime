# 长 thinking 多模型比较

运行 `compare_thinking.py`，读取上级原始训练轨迹和 `../../model_name.txt`。每个候选模型分 3 批生成 105 条较长的英文决策解释，每批都读取完整 212 条消息及 41 张图像。只有 `<think>` 内容改变；原轨迹不修改。

```bash
python compare_thinking.py
```

程序使用隐藏输入提示读取指定 API key，不把 key 写入源码、日志或生成文件，也不使用旧 Codex key 作为替代。也可通过 `--api-key-env` 指定一个显式环境变量。已完成结果有缓存，可继续执行；`--dry-run` 不调用 API。

模型列表修正后，可用 `--stage generate --only-models cl-fa-5-2-a cl-op-5-5-a` 只重试修正项，再用 `--stage judge` 更新完整对比。`--stage report` 只从现有评审重新生成报告，不调用 API。若推荐版本改变，旧文件会保留在 `recommendation_history/`。

长度按决策复杂度设置。生成后进行全量结构检查，再用两个候选模型作匿名盲评，候选顺序随机化；评审第一名不一致时增加第三位。盲评覆盖 24 个按阶段均匀选取的决策。分数侧重证据、无后见信息和实际动作一致性，不按最长者获胜。

各模型结果位于 `models/<模型名>/trajectory_with_thinking.txt`。最终输出 `对比结论.md`、`comparison_results.json`、`comparison_metrics.csv` 和 `recommended_trajectory.txt`。中间失败和模型标注保留在各自目录；未完成模型不会被替换或伪造结果。

这些 thinking 是模型生成的详细决策解释，不是原始加密思维的恢复。证据索引检查和模型盲评不能保证完全无后见偏差；结论限于这条轨迹，训练前仍需检查关键操作。

`verify_artifacts.py --require-comparison` 离线核查 105 条标注、长度下限、源文件/图像哈希、全量非 thinking 内容不变及推荐文件一致性，结果写入 `integrity_validation.json`。`inspect_model_access.py` 用隐藏输入的同一 key 检查精确名称的 Chat 接口，`--protocol anthropic` 检查 Messages 接口；仅做可用性诊断，不参与质量评分。
