# Mooncake rollout 数据传输

`mooncake` 传输把每个训练 rank 的 rollout 批次存成一个
[Mooncake](https://github.com/kvcache-ai/Mooncake) 结构化对象，Ray 只传一个句柄，
张量走 Mooncake transfer engine，不再经过 Ray object store。

rollout 批次是变长的：每条样本的 token 和 mask 长度不同。Mooncake 用扁平缓冲加
offset 存这些字段，传输时不按最长样本补齐。每条样本的 metadata、prompt 和多模态
输入放在同一个结构化对象里，训练侧拿到的仍然是 `object-store` 传输会给出的那份
dict。

## 启用方式

在所有 rollout 和训练节点安装 Mooncake 0.3.14 或更高版本，并启动一个 Mooncake
master。更早的 wheel 还没有本传输使用的统一结构化对象 `put`/`get` 接口：

```bash
pip install 'mooncake-transfer-engine>=0.3.14'
mooncake_master --enable_http_metadata_server=true --http_metadata_server_port=18080
```

让所有节点指向同一个 master 和 metadata server：

```bash
export MOONCAKE_MASTER=<master-host>:50051
export MOONCAKE_TE_META_DATA_SERVER=http://<master-host>:18080/metadata
export MOONCAKE_LOCAL_HOSTNAME=<本机IP>
export MOONCAKE_PROTOCOL=rdma        # 或 tcp
export MOONCAKE_DEVICE=<rdma设备>    # tcp 时留空
```

训练命令加上 `--rollout-data-transport mooncake`。其余 `setup` 参数可以用 JSON 覆盖：

```bash
--rollout-data-transport mooncake \
--mooncake-store-init-kwargs '{"global_segment_size": "16gb"}'
```

只有 rollout manager 贡献 store segment，训练节点以读者身份加入，通过同一个
master 读取。

## 行为说明

- 每个 DP rank 的批次是一个对象，位于 namespace `vime`、partition `dp<rank>`、
  stage `rollout-<rollout_id>`。
- 张量字段使用 ragged-tensor 编码；标量行、prompt、样本级 metadata 和多模态输入
  各自使用对应编码。
- `raw_reward`、`total_lengths` 和 DP 调度信息这类整批字段存在对象 metadata 中，
  不会被误判为按行对齐的数据。
- 训练步消费完数据后，driver 删除该批次的对象；训练失败时跳过清理，对象随 store
  会话回收。

默认仍是 `--rollout-data-transport object-store`，straw 和 nixl 不受影响。Mooncake
只改变训练批次从 rollout manager 到训练侧的传输方式，可以和任意放置或异步模式组合。

## 验证范围

单元测试用进程内 store 覆盖编码往返、字段归位和清理，不需要 Mooncake master。
端到端收益取决于网络：切换生产任务前，先用自己的批大小对比 `step_time`。
