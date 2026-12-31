# 不增加训练通信的 token 与 loss 采集

先用 `research(action="stage", directory="search/impl", modules=["batch_identity","observations"])` 暂存两个模块，放到训练端本轮可导入的目录。每个逻辑 DP rank 至少选一个固定报告者。只适用于同一报告者能看到完整本地输入和损失处最终二值掩码、每步微批数固定且按微批、DP rank、批内行分发的情况。遇到切分行、流水线两端分离或重排，先[核对实际分片与顺序](tools.md)。

把以下片段接到对应的真实调用点。先确认 num_tokens 来自同一局部损失调用，不能按返回元组的位置猜含义。已有 `BatchCapture` 时复用它。保留训练本身的归约与互联核验。

```python
from batch_identity import BatchCapture
from observations import emit_batch

cap = BatchCapture(rank=global_rank, dp_rank=dp_rank, dp=dp_size,
                   micro_batch=mbs, micro_batches=nmb, seq_length=length)

# step 从 1 开始，mb 是从 0 开始的逻辑编号。取数时保存完整四个字段。
cap.inputs(step, mb, dict(tokens=tokens, labels=labels,
                          position_ids=position_ids, loss_mask=input_mask))
# 实际损失计算处保存最终掩码和框架对同一微批返回的归约前计数。
cap.loss(step, mb, effective_mask, num_tokens)
# 每步一次。只传实际成功标志，缺少已核实的全局初态时省略 initial_id。
cap.finish(step, updated=optimizer_succeeded)

# 所有计时结束后，各报告者分别写入自己的作业日志。
emit_batch(cap)
```

`measure.training` 从各端日志按 DP rank 和逻辑微批汇合，检查重复副本一致并去重，逐微批核对掩码与框架计数。不要再发全局 `update`，不要在单个 rank 分支调用 `all_reduce`，也不要用本地计数乘 DP、总位置数或自行重算的掩码和填补分母。拿不到同范围的框架计数时，保留已有日志和证据缺口，不声明已核实的有效吞吐。

若后续步骤中断，emit_batch 在完整校验失败时尽力将已调用 finish 的本地更新信号写到独立的 TRAINING_RSI_LOCAL 行，再抛出原异常。只有能执行清理代码的进程才可能留下这些行。不要在计时中额外同步或写盘。用 experiment 的 diagnose 查 diagnostic_local_finishes。缺失不能推定跳步，本地报告不能证明所有 rank 成功，也不会进入正式测量。

## 逐步损失另行核实

- 上述记录能核对 token，不能生成全局 loss。仅当框架本来就提供同一次成功更新的**全局单步损失和全局真实分母**，才由一个报告者在计时后逐步发出下列独立观测。先核实数值含义、归约组和覆盖步数。单卡标量、张量首元素、各卡局部均值的平均、累计打印均值都不能替代。
- `emit("update_loss", iteration=step, reduction="global", loss_steps=1, reported_tokens=observed_global_count, value=observed_global_loss)`
- 缺任一项就省略 `update_loss`。两侧只能同源比较。若只能用打印值，在实际打印端读取真实计时与损失累计步数，再按[日志跨度](native.md)记录 `log_span`。禁止从打印频率猜两个分母都是 1。跨度未知只报告日志值，不能认定逐步损失等价或单步计时已核实。

### 将已归约的损失和分母延后读回

若实际执行路径已提供同一更新的全局损失总和与真实全局有效 token 数，可让唯一报告者使用 `observations.UpdateLossCapture`。只接收已完成归约的同口径标量，不能传入均值、本地统计或自行推算的分母。

```python
collector = observations.UpdateLossCapture()
# 在每步的真实归约点记录。已是张量时无需提前 .item()。
collector.add(iteration, global_loss_sum, global_token_count)
# 计时结束后，整次作业只输出一次。
for event in collector.events():
    observations.emit(**event)
```

张量在调用时脱离计算图并复制，计时后才读回。工具不发起通信、不假设哪张卡是报告者，也不四舍五入修补分母。捕获、同步、峰值读数和打印累计范围各自按实际入口核对。
