"""Mooncake rollout transport: field placement and an in-process round trip.

The codec and manifest code is exercised for real; only the object store is
replaced, so the tests run on CPU without a Mooncake master or RDMA device.
"""

import importlib.util
import sys
import types
from types import SimpleNamespace

import pytest
import torch

if importlib.util.find_spec("mooncake") is None:
    pytest.skip("mooncake-transfer-engine is not installed", allow_module_level=True)


class _MemoryStore:
    """BundleStore subset backed by a dict."""

    def __init__(self):
        self.objects = {}

    def put(self, key, value, config=None):
        self.objects[key] = bytes(value)
        return 0

    def get(self, key):
        return self.objects[key]

    def remove(self, key, force=False):
        return 0 if self.objects.pop(key, None) is not None else -704

    def is_exist(self, key):
        return 1 if key in self.objects else 0


class _FixedTransfer:
    """Shared transfer instance so readers see the writer's objects."""

    def __init__(self, transfer):
        self.transfer = transfer

    def __call__(self, config_items):
        return self.transfer


def _install_write_config_shim():
    """Let the codec path run where the native store build is absent.

    The transport only reads ReplicateConfig for write grouping, and this test
    replaces the store itself, so an importable value object is enough.
    """
    try:
        import mooncake.store  # noqa: F401

        return
    except ImportError:
        pass

    module = types.ModuleType("mooncake.store")

    class ReplicateConfig:
        def __init__(self):
            self.group_ids = []

    module.ReplicateConfig = ReplicateConfig
    sys.modules["mooncake.store"] = module


_install_write_config_shim()

pytest.importorskip("mooncake.structured_object_store")

from vime.data import mooncake_transport  # noqa: E402
from vime.data.mooncake_transport import cleanup_train_batches, load_train_batch, publish_train_batch  # noqa: E402


@pytest.fixture
def memory_store(monkeypatch):
    from mooncake.structured_object_store import MooncakeBundleTransfer

    monkeypatch.setenv("MOONCAKE_LOCAL_HOSTNAME", "127.0.0.1")
    store = _MemoryStore()
    transfer = MooncakeBundleTransfer(store, key_prefix="vime-test")
    monkeypatch.setattr(mooncake_transport, "_cached_transfer", _FixedTransfer(transfer))
    return store, transfer


def _train_batch():
    tokens = [torch.tensor([10, 11, 12]), torch.tensor([20]), torch.tensor([30, 31, 32, 33])]
    return {
        "tokens": tokens,
        "loss_masks": [torch.ones(len(token), dtype=torch.int) for token in tokens],
        "rollout_log_probs": [torch.zeros(len(token), dtype=torch.float32) for token in tokens],
        "rollout_mask_sums": torch.tensor([3.0, 1.0, 4.0]),
        "response_lengths": [3, 1, 4],
        "rewards": [1.0, 0.5, -1.0],
        "truncated": [False, True, False],
        "round_number": [0, 0, 0],
        "sample_indices": [0, 1, 2],
        "rollout_ids": [1, 1, 1],
        "source_names": ["math", "math", "code"],
        "prompt": ["a", "b", "c"],
        "metadata": [{"k": 1}, {"k": 2}, {"k": 3}],
        "multimodal_train_inputs": [None, None, None],
        "partition": [2, 0, 1],
        "raw_reward": [1.0, 0.5, -1.0],
        "total_lengths": [12, 8, 20],
        "global_batch_sizes": [1, 2],
        "num_microbatches": 2,
        "micro_batch_indices": [0, 0, 1],
    }


def _args(**overrides):
    return SimpleNamespace(rollout_data_transport="mooncake", mooncake_store_init_kwargs=None, **overrides)


def test_round_trip_returns_object_store_shape(memory_store):
    data = _train_batch()

    ref = publish_train_batch(_args(), data, rollout_id=7, rank=1)
    restored = load_train_batch(ref)

    assert ref.batch_size == 3
    assert set(restored) == set(data)
    for key in ("tokens", "loss_masks", "rollout_log_probs"):
        assert len(restored[key]) == len(data[key])
        for got, want in zip(restored[key], data[key], strict=True):
            assert torch.equal(got, want)
    assert torch.equal(restored["rollout_mask_sums"], data["rollout_mask_sums"])
    for key in (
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
        "partition",
        "raw_reward",
        "total_lengths",
        "global_batch_sizes",
        "num_microbatches",
        "micro_batch_indices",
    ):
        assert restored[key] == data[key], key


def test_schedule_fields_stay_out_of_row_aligned_sections(memory_store):
    _, transfer = memory_store
    data = _train_batch()

    ref = transfer.put(data, type="dict", field_schemas=mooncake_transport._field_schemas(data))

    assert set(ref.meta_info) == {
        "raw_reward",
        "total_lengths",
        "global_batch_sizes",
        "num_microbatches",
        "micro_batch_indices",
    }
    for name in ("global_batch_sizes", "num_microbatches", "micro_batch_indices"):
        assert name not in ref.field_index


def test_cleanup_removes_published_objects(memory_store):
    store, _ = memory_store
    ref = publish_train_batch(_args(), _train_batch(), rollout_id=3, rank=0)
    assert store.objects

    cleanup_train_batches([ref])

    assert store.objects == {}


def test_handle_stays_small(memory_store):
    import pickle

    ref = publish_train_batch(_args(), _train_batch(), rollout_id=0, rank=0)

    assert len(pickle.dumps(ref.handle)) < 8192


def test_missing_package_names_the_install_step(monkeypatch):
    monkeypatch.setattr(mooncake_transport, "_missing_module", lambda: "mooncake")

    with pytest.raises(ModuleNotFoundError, match="mooncake-transfer-engine"):
        mooncake_transport.check_mooncake_available()


def test_store_kwargs_must_be_a_json_object():
    with pytest.raises(TypeError, match="JSON object"):
        mooncake_transport._store_config(["not", "a", "mapping"], contribute_segment=True)
