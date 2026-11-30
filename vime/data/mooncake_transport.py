"""Mooncake structured-object transport for rollout training batches.

Each trainer rank's batch is published as one Mooncake structured object
(DataProto payload) and only a small handle travels through Ray. The payload
keeps the flat dict shape used by the object-store transport, so training code
sees the same data either way.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from functools import cache
from typing import Any

import numpy as np

MOONCAKE_TRANSPORT = "mooncake"

_KEY_PREFIX = "vime-rollout"
_NAMESPACE = "vime"

# Per-row tensor fields produced by tensorize_rollout_data_for_training.
# They are ragged, so they travel as flat buffers plus offsets.
_RAGGED_TENSOR_FIELDS = (
    "tokens",
    "loss_masks",
    "rollout_log_probs",
    "rollout_topk_token_ids",
    "rollout_topk_log_probs",
    "rollout_top_p_token_ids",
    "rollout_top_p_token_offsets",
    "rollout_top_p_log_probs",
    "teacher_log_probs",
    "rollout_routed_experts",
)

# Row-aligned fields whose codec follows from the values themselves: numeric
# scalars, strings, per-sample dicts and multimodal inputs.
_ROW_ALIGNED_FIELDS = (
    "partition",
    "response_lengths",
    "rewards",
    "truncated",
    "round_number",
    "sample_indices",
    "rollout_ids",
    "source_names",
    "prompt",
    "metadata",
    "multimodal_train_inputs",
)

# Whole-batch and schedule fields. Their length is unrelated to this rank's row
# count, so they must never be classified as row-aligned.
_SCHEDULE_FIELDS = (
    "raw_reward",
    "total_lengths",
    "global_batch_sizes",
    "num_microbatches",
    "micro_batch_indices",
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MooncakeTrainBatchRef:
    """Handle to one rank's training batch stored in Mooncake."""

    handle: dict[str, Any]
    batch_size: int
    rollout_id: int
    rank: int
    init_kwargs: dict[str, Any] = field(default_factory=dict)


def use_mooncake(args) -> bool:
    return getattr(args, "rollout_data_transport", "object-store") == MOONCAKE_TRANSPORT


def check_mooncake_available() -> None:
    """Fail during argument validation when the Mooncake package is missing."""
    missing = _missing_module()
    if missing is not None:
        raise ModuleNotFoundError(
            "--rollout-data-transport mooncake requires mooncake-transfer-engine>=0.3.14 "
            "for the unified structured-object put/get API. Install it on every rollout "
            "and training node: pip install 'mooncake-transfer-engine>=0.3.14'",
            name=missing,
        )


def publish_train_batch(args, data: dict, *, rollout_id: int, rank: int) -> MooncakeTrainBatchRef:
    """Store one rank's batch in Mooncake and return its handle."""
    from mooncake.structured_object_store import export_ref

    init_kwargs = dict(getattr(args, "mooncake_store_init_kwargs", None) or {})
    ref = _transfer(init_kwargs, contribute_segment=True).put(
        data,
        type="dict",
        namespace=_NAMESPACE,
        partition=f"dp{rank}",
        stage=f"rollout-{rollout_id}",
        field_schemas=_field_schemas(data),
    )
    return MooncakeTrainBatchRef(
        handle=export_ref(ref),
        batch_size=int(ref.batch_size),
        rollout_id=rollout_id,
        rank=rank,
        init_kwargs=init_kwargs,
    )


def load_train_batch(ref: MooncakeTrainBatchRef) -> dict:
    """Materialize a published batch as the flat dict the trainers already use."""
    from mooncake.structured_object_store import import_ref

    data = _transfer(ref.init_kwargs, contribute_segment=False).get(import_ref(ref.handle), type="dict")
    return _object_store_shape(data)


def cleanup_train_batches(refs) -> None:
    """Remove published objects once training consumed them."""
    for ref in _iter_refs(refs):
        _transfer(ref.init_kwargs, contribute_segment=False).cleanup_dataproto(ref.handle)


def _iter_refs(refs):
    for ref in refs if isinstance(refs, (list, tuple)) else [refs]:
        if hasattr(ref, "inner"):
            import ray

            ref = ray.get(ref.inner)
        if isinstance(ref, MooncakeTrainBatchRef):
            yield ref


def _object_store_shape(data: dict) -> dict:
    """Match the object-store contract: lists for array fields, tensors untouched."""
    return {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in data.items()}


def _field_schemas(data: dict) -> dict:
    from mooncake.structured_object_store import FieldSchema

    schemas = {}
    for name in _RAGGED_TENSOR_FIELDS:
        if name in data:
            schemas[name] = FieldSchema(
                codec="ragged_tensor", nullable=True, metadata={"section": "non_tensor_batch"}
            )
    for name in _ROW_ALIGNED_FIELDS:
        if name in data:
            schemas[name] = FieldSchema(
                codec=_row_codec(data[name]), nullable=True, metadata={"section": "non_tensor_batch"}
            )
    for name in _SCHEDULE_FIELDS:
        if name in data:
            schemas[name] = FieldSchema(codec="auto", nullable=True, metadata={"section": "meta_info"})
    return schemas


def _row_codec(values) -> str:
    """Inference rejects a column of nulls; such a column still has to round trip."""
    if isinstance(values, (list, tuple)) and values and all(value is None for value in values):
        return "json_ragged"
    return "auto"


def _transfer(init_kwargs: dict, *, contribute_segment: bool):
    config = _store_config(init_kwargs, contribute_segment=contribute_segment)
    return _cached_transfer(tuple(sorted(config.items())))


@cache
def _cached_transfer(config_items: tuple[tuple[str, Any], ...]):
    from mooncake.store import MooncakeDistributedStore
    from mooncake.structured_object_store import MooncakeBundleTransfer

    store = MooncakeDistributedStore()
    ret = store.setup(dict(config_items))
    if ret != 0:
        raise RuntimeError(f"Mooncake store setup failed: {ret}")
    return MooncakeBundleTransfer(store, key_prefix=_KEY_PREFIX)


def _store_config(init_kwargs: dict | None, *, contribute_segment: bool) -> dict[str, Any]:
    overrides = init_kwargs or {}
    if not isinstance(overrides, dict):
        raise TypeError(f"--mooncake-store-init-kwargs must be a JSON object, got {type(overrides).__name__}")
    # Only the producer contributes a segment; readers join without one.
    if contribute_segment:
        segment_size = _parse_size(
            overrides.get("global_segment_size") or os.getenv("MOONCAKE_GLOBAL_SEGMENT_SIZE", str(8 * 1024**3))
        )
    else:
        segment_size = 0
    return {
        "local_hostname": str(overrides.get("local_hostname") or _local_hostname()),
        "metadata_server": str(
            overrides.get("metadata_server") or os.getenv("MOONCAKE_TE_META_DATA_SERVER", "P2PHANDSHAKE")
        ),
        "global_segment_size": segment_size,
        "local_buffer_size": _parse_size(
            overrides.get("local_buffer_size") or os.getenv("MOONCAKE_LOCAL_BUFFER_SIZE", str(4 * 1024**3))
        ),
        "protocol": str(overrides.get("protocol") or os.getenv("MOONCAKE_PROTOCOL", "rdma")),
        "rdma_devices": str(overrides.get("device_name") or os.getenv("MOONCAKE_DEVICE", "")),
        "master_server_addr": str(overrides.get("master_server_address") or os.getenv("MOONCAKE_MASTER", "")),
    }


def _parse_size(value: Any) -> int:
    if isinstance(value, int):
        return value
    text = str(value).strip().lower()
    units = {"kb": 1024, "mb": 1024**2, "gb": 1024**3, "k": 1024, "m": 1024**2, "g": 1024**3}
    for suffix, multiplier in units.items():
        if text.endswith(suffix):
            return int(float(text[: -len(suffix)]) * multiplier)
    return int(text)


def _local_hostname() -> str:
    value = os.getenv("MOONCAKE_LOCAL_HOSTNAME") or os.getenv("LOCAL_HOSTNAME")
    if value:
        return value
    import ray

    return ray.util.get_node_ip_address()


def _missing_module() -> str | None:
    try:
        import mooncake.structured_object_store  # noqa: F401
    except ModuleNotFoundError as error:
        return error.name or "mooncake"
    return None
