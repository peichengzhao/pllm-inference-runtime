from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from pllm.vllm_hiberstate_runtime import (
    TensorStateSerializer,
    runner_session_manifest,
    scheduler_session_manifest,
    validate_session_state,
)


def test_tensor_state_streaming_round_trip_and_deduplicates_storage(
    tmp_path: Path,
) -> None:
    backing = torch.arange(48, dtype=torch.uint8)
    caches = [backing[:32], backing[16:], torch.arange(8, dtype=torch.uint8)]
    session = {
        "requests": [{"request_id": "chatcmpl-1"}],
        "committed_tokens": 9,
    }
    serializer = TensorStateSerializer(tmp_path, chunk_bytes=7)

    snapshot = serializer.snapshot(caches, session, model_fingerprint="f" * 64)
    expected = [tensor.clone() for tensor in caches]
    backing.zero_()
    caches[2].fill_(255)
    restored = serializer.restore(caches)

    assert snapshot["cache_storage_count"] == 2
    assert restored["restore_validated"] is True
    assert restored["physical_restore_validated"] is True
    assert restored["exact_same_request"] is True
    assert all(torch.equal(actual, wanted) for actual, wanted in zip(caches, expected))
    status = json.loads((tmp_path / "serializer.json").read_text())
    assert status["original_request_ids"] == ["chatcmpl-1"]

    finalized = serializer.mark_exact_continuation(
        scheduler_validation={"validated": True},
        worker_validation={"validated": True},
    )
    assert finalized["continuation_mode"] == "same_request_physical_restore"
    assert finalized["same_request_recompute"] is False
    assert finalized["scheduler_validation"]["validated"] is True
    assert finalized["worker_validation"]["validated"] is True


def test_tensor_state_restore_rejects_corrupt_chunk(tmp_path: Path) -> None:
    cache = torch.arange(16, dtype=torch.uint8)
    serializer = TensorStateSerializer(tmp_path, chunk_bytes=4)
    snapshot = serializer.snapshot(
        [cache],
        {"requests": [{"request_id": "request-2"}], "committed_tokens": 1},
        model_fingerprint="f" * 64,
    )
    transaction = Path(snapshot["transaction"])
    chunk = next(transaction.glob("cache-storage-*.chunk"))
    chunk.write_bytes(b"bad")

    with pytest.raises(ValueError, match="chunk"):
        serializer.restore([cache])


def test_tensor_state_restore_matches_stable_paths_not_allocation_addresses(
    tmp_path: Path,
) -> None:
    first = torch.full((16,), 11, dtype=torch.uint8)
    second = torch.full((16,), 22, dtype=torch.uint8)
    serializer = TensorStateSerializer(tmp_path, chunk_bytes=5)
    snapshot = serializer.snapshot(
        {"attention": first, "mamba": second},
        {"requests": [{"request_id": "request-paths"}], "committed_tokens": 3},
        model_fingerprint="f" * 64,
    )

    # Wake-up may allocate equal-sized cache storages in a different address order.
    restored_second = torch.zeros_like(second)
    restored_first = torch.zeros_like(first)
    serializer.restore({"attention": restored_first, "mamba": restored_second})

    assert torch.equal(restored_first, first)
    assert torch.equal(restored_second, second)
    manifest = json.loads(
        (Path(snapshot["transaction"]) / "commit.json").read_text()
    )
    paths = [
        row["metadata"]["logical_path"]
        for row in manifest["components"]
        if row["name"].startswith("cache-storage-")
    ]
    assert paths == ["$.d0", "$.d1"]


def test_hot_restore_validates_ssd_layout_without_overwriting_resident_bytes(
    tmp_path: Path,
) -> None:
    cache = torch.arange(16, dtype=torch.uint8)
    serializer = TensorStateSerializer(tmp_path, chunk_bytes=4)
    serializer.snapshot(
        [cache],
        {"requests": [{"request_id": "request-hot"}], "committed_tokens": 5},
        model_fingerprint="f" * 64,
    )
    cache.add_(1)

    restored = serializer.validate_resident_hot_restore([cache])

    assert restored["restore_validated"] is True
    assert restored["restore_source"] == "cumem_pinned_host_with_ssd_durable_copy"
    assert torch.equal(cache, torch.arange(1, 17, dtype=torch.uint8))


def test_hot_restore_rejects_changed_cache_layout(tmp_path: Path) -> None:
    serializer = TensorStateSerializer(tmp_path, chunk_bytes=4)
    serializer.snapshot(
        [torch.zeros(16, dtype=torch.uint8)],
        {"requests": [{"request_id": "request-hot-layout"}]},
        model_fingerprint="f" * 64,
    )

    with pytest.raises(RuntimeError, match="layout changed"):
        serializer.validate_resident_hot_restore(
            [torch.zeros(8, dtype=torch.uint8)]
        )


def test_cumem_cold_restore_stages_only_from_ssd(tmp_path: Path) -> None:
    cache = torch.arange(32, dtype=torch.uint8)
    pointer = cache.untyped_storage().data_ptr()
    allocation = SimpleNamespace(
        handle=(0, cache.untyped_storage().nbytes(), pointer, 1),
        tag="kv_cache",
        cpu_backup_tensor=None,
        is_asleep=False,
    )
    allocator = SimpleNamespace(pointer_to_data={pointer: allocation})
    serializer = TensorStateSerializer(tmp_path, chunk_bytes=7)
    serializer.snapshot(
        [cache],
        {"requests": [{"request_id": "request-cold"}], "committed_tokens": 6},
        model_fingerprint="f" * 64,
        allocator=allocator,
    )

    expected = cache.clone()
    cache.zero_()
    allocation.is_asleep = True
    restored = serializer.stage_cumem_cold_restore([cache], allocator)

    assert torch.equal(cache, torch.zeros_like(cache))
    assert torch.equal(allocation.cpu_backup_tensor, expected)
    assert restored["restore_source"] == "ssd_cold_to_pinned_staging_then_cumem"
    assert restored["cache_bytes"] == expected.numel()


def test_cumem_cold_restore_rejects_a_host_hot_backup(tmp_path: Path) -> None:
    cache = torch.arange(16, dtype=torch.uint8)
    pointer = cache.untyped_storage().data_ptr()
    allocation = SimpleNamespace(
        handle=(0, cache.untyped_storage().nbytes(), pointer, 1),
        tag="kv_cache",
        cpu_backup_tensor=None,
        is_asleep=False,
    )
    allocator = SimpleNamespace(pointer_to_data={pointer: allocation})
    serializer = TensorStateSerializer(tmp_path, chunk_bytes=4)
    serializer.snapshot(
        [cache],
        {"requests": [{"request_id": "request-not-hot"}]},
        model_fingerprint="f" * 64,
        allocator=allocator,
    )
    allocation.is_asleep = True
    allocation.cpu_backup_tensor = cache.clone()

    with pytest.raises(RuntimeError, match="resident host backup"):
        serializer.stage_cumem_cold_restore([cache], allocator)


def test_scheduler_manifest_captures_tokens_sampling_and_blocks() -> None:
    request = SimpleNamespace(
        status=2,
        prompt_token_ids=[1, 2],
        output_token_ids=[3, 4],
        spec_token_ids=[5],
        num_computed_tokens=3,
        num_output_placeholders=1,
        sampling_params=SimpleNamespace(
            seed=7, temperature=0.1, top_p=0.9, top_k=20, max_tokens=8
        ),
    )
    manager = SimpleNamespace(get_block_ids=lambda _request_id: ([11, 12], [21]))
    scheduler = SimpleNamespace(
        requests={"request-3": request},
        kv_cache_manager=manager,
        pause_state="paused_all",
    )

    manifest = scheduler_session_manifest(scheduler)

    row = manifest["requests"][0]
    assert row["request_id"] == "request-3"
    assert row["output_token_ids"] == [3, 4]
    assert row["block_ids"] == [[11, 12], [21]]
    assert row["sampling"]["seed"] == 7
    assert manifest["committed_tokens"] == 2
    assert "captured_at" not in manifest


def test_runner_manifest_captures_request_batch_blocks_and_generator() -> None:
    generator = torch.Generator().manual_seed(17)
    request = SimpleNamespace(
        num_computed_tokens=4,
        output_token_ids=[8, 9],
        block_ids=([2, 3], [7]),
        generator=generator,
    )
    table = SimpleNamespace(
        get_numpy_array=lambda: torch.tensor([[2, 3, 0]]).numpy(),
        num_blocks_per_row=[2],
    )
    input_batch = SimpleNamespace(
        req_ids=["request-4"],
        req_id_to_index={"request-4": 0},
        num_computed_tokens_cpu=[4],
        block_table=SimpleNamespace(block_tables=[table]),
        prev_req_id_to_index=None,
    )
    runner = SimpleNamespace(
        requests={"request-4": request},
        input_batch=input_batch,
        mamba_state_idx={"request-4": 1},
    )

    manifest = runner_session_manifest(runner)

    assert manifest["requests"][0]["generator_sha256"]
    assert manifest["input_batch"]["block_tables"] == [[[2, 3]]]
    assert manifest["mamba_state_idx"] == {"request-4": 1}
    assert validate_session_state(manifest, manifest, scope="worker")["validated"]


def test_session_validation_rejects_changed_request_state() -> None:
    with pytest.raises(RuntimeError, match="scheduler changed while hibernated"):
        validate_session_state(
            {"num_computed_tokens": 10},
            {"num_computed_tokens": 0},
            scope="scheduler",
        )
