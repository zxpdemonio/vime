# Mooncake rollout data transport

The `mooncake` transport stores each trainer rank's rollout batch as a
[Mooncake](https://github.com/kvcache-ai/Mooncake) structured object and sends
only a small handle through Ray. Tensors move over the Mooncake transfer engine
instead of Ray's object store.

Rollout batches are ragged: every sample has its own token and mask length.
Mooncake stores those fields as flat buffers plus offsets, so a batch is not
padded to the longest sample on the wire. Per-sample metadata, prompts and
multimodal inputs travel in the same structured object, so the trainer receives
exactly the dict the `object-store` transport would have produced.

## Enable it

Install Mooncake 0.3.14 or newer on every rollout and training node, and run one
Mooncake master. Earlier wheels predate the unified structured-object `put`/`get`
API this transport calls:

```bash
pip install 'mooncake-transfer-engine>=0.3.14'
mooncake_master --enable_http_metadata_server=true --http_metadata_server_port=18080
```

Point every node at the same master and metadata server:

```bash
export MOONCAKE_MASTER=<master-host>:50051
export MOONCAKE_TE_META_DATA_SERVER=http://<master-host>:18080/metadata
export MOONCAKE_LOCAL_HOSTNAME=<this-node-ip>
export MOONCAKE_PROTOCOL=rdma        # or tcp
export MOONCAKE_DEVICE=<rdma-device> # empty for tcp
```

Then add `--rollout-data-transport mooncake` to the training command. Any
remaining `setup` argument can be overridden as JSON:

```bash
--rollout-data-transport mooncake \
--mooncake-store-init-kwargs '{"global_segment_size": "16gb"}'
```

Only the rollout manager contributes a store segment; trainers join without one
and read through the same master.

## Behaviour

- Each DP rank's batch is one object under namespace `vime`, partition
  `dp<rank>`, stage `rollout-<rollout_id>`.
- Tensor fields use the ragged-tensor codec; scalar rows, prompts, per-sample
  metadata and multimodal inputs keep their own codecs.
- Whole-batch fields such as `raw_reward`, `total_lengths` and the DP schedule
  stay in the object's metadata, so they are never mistaken for row-aligned
  data.
- The driver deletes a batch's objects after the training step consumes it.
  Failed steps skip cleanup and leave the objects to the store session.

The default remains `--rollout-data-transport object-store`; straw and nixl are
unaffected. Combine Mooncake with any rollout placement or async mode, since it
only changes how the train batch travels from the rollout manager to the
trainers.

## Validation scope

Unit tests cover the codec round trip, field placement and cleanup with an
in-process store, so they run without a Mooncake master. End-to-end numbers
depend on the fabric: compare `step_time` for your own batch sizes before
switching a production job.
