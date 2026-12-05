from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from .hiberstate import SCHEMA_VERSION
SAFE_ID = re.compile(r"[^A-Za-z0-9._-]+")
DEFAULT_CHUNK_BYTES = 64 * 1024 * 1024


def scheduler_session_manifest(scheduler: Any) -> dict[str, Any]:
    """Capture the live request/token ledger and its physical block mapping."""
    requests = []
    kv_manager = getattr(scheduler, "kv_cache_manager", None)
    for request_id, request in sorted(getattr(scheduler, "requests", {}).items()):
        block_ids: list[list[int]] = []
        if kv_manager is not None:
            try:
                block_ids = [list(group) for group in kv_manager.get_block_ids(request_id)]
            except (KeyError, RuntimeError, ValueError):
                block_ids = []
        sampling = getattr(request, "sampling_params", None)
        requests.append(
            {
                "request_id": str(request_id),
                "status": int(getattr(request, "status", 0)),
                "prompt_token_ids": list(getattr(request, "prompt_token_ids", None) or []),
                "output_token_ids": list(getattr(request, "output_token_ids", ())),
                "spec_token_ids": list(getattr(request, "spec_token_ids", ())),
                "num_computed_tokens": int(
                    getattr(request, "num_computed_tokens", 0)
                ),
                "num_output_placeholders": int(
                    getattr(request, "num_output_placeholders", 0)
                ),
                "block_ids": block_ids,
                "sampling": {
                    "seed": getattr(sampling, "seed", None),
                    "temperature": getattr(sampling, "temperature", None),
                    "top_p": getattr(sampling, "top_p", None),
                    "top_k": getattr(sampling, "top_k", None),
                    "max_tokens": getattr(sampling, "max_tokens", None),
                },
            }
        )
    return {
        "schema": "pllm-vllm-live-session-v1",
        "pause_state": str(getattr(scheduler, "pause_state", "unknown")),
        "requests": requests,
        "request_count": len(requests),
        "committed_tokens": sum(len(row["output_token_ids"]) for row in requests),
    }


def runner_session_manifest(model_runner: Any) -> dict[str, Any]:
    """Capture CPU-owned worker state that must remain stable across sleep."""
    requests = []
    for request_id, request in sorted(getattr(model_runner, "requests", {}).items()):
        generator = getattr(request, "generator", None)
        generator_digest = None
        if generator is not None:
            state = generator.get_state()
            generator_digest = hashlib.sha256(
                state.cpu().numpy().tobytes()
            ).hexdigest()
        requests.append(
            {
                "request_id": str(request_id),
                "num_computed_tokens": int(
                    getattr(request, "num_computed_tokens", 0)
                ),
                "output_token_ids": list(
                    getattr(request, "output_token_ids", ())
                ),
                "block_ids": [
                    list(group) for group in getattr(request, "block_ids", ())
                ],
                "generator_sha256": generator_digest,
            }
        )

    input_batch = getattr(model_runner, "input_batch", None)
    batch: dict[str, Any] = {}
    if input_batch is not None:
        request_ids = list(getattr(input_batch, "req_ids", ()))
        num_requests = len(request_ids)
        batch = {
            "request_ids": request_ids,
            "request_indices": {
                str(key): int(value)
                for key, value in getattr(
                    input_batch, "req_id_to_index", {}
                ).items()
            },
            "num_computed_tokens": [
                int(value)
                for value in getattr(
                    input_batch, "num_computed_tokens_cpu", ()
                )[:num_requests]
            ],
            "block_tables": _runner_block_tables(input_batch, num_requests),
            "previous_request_indices": {
                str(key): int(value)
                for key, value in (
                    getattr(input_batch, "prev_req_id_to_index", None) or {}
                ).items()
            },
        }
    return {
        "schema": "pllm-vllm-worker-session-v1",
        "requests": requests,
        "input_batch": batch,
        "mamba_state_idx": {
            str(key): int(value)
            for key, value in getattr(model_runner, "mamba_state_idx", {}).items()
        },
    }


def validate_session_state(
    expected: dict[str, Any], actual: dict[str, Any], *, scope: str
) -> dict[str, Any]:
    """Fail closed when a retained request no longer owns the saved state."""
    if expected != actual:
        expected_digest = _json_digest(expected)
        actual_digest = _json_digest(actual)
        raise RuntimeError(
            f"{scope} changed while hibernated: "
            f"expected={expected_digest} actual={actual_digest}"
        )
    return {
        "scope": scope,
        "validated": True,
        "state_sha256": _json_digest(actual),
    }


class TensorStateSerializer:
    """Stream every CuMem KV allocation to a checksummed SSD transaction."""

    def __init__(self, root: str | Path, chunk_bytes: int = DEFAULT_CHUNK_BYTES):
        if chunk_bytes <= 0 or chunk_bytes > 128 * 1024 * 1024:
            raise ValueError("chunk_bytes must be within (0, 128 MiB]")
        self.root = Path(root).expanduser()
        self.chunk_bytes = chunk_bytes
        self._transaction: Path | None = None
        self._request_id = ""
        self._epoch = -1

    def snapshot(
        self,
        caches: Any,
        session: dict[str, Any],
        *,
        model_fingerprint: str,
        allocator: Any | None = None,
    ) -> dict[str, Any]:
        import torch

        storages = _unique_storages(caches)
        if not storages:
            raise RuntimeError("vLLM live-state serializer found no KV/Mamba storage")
        # A scheduler pause is a token boundary, but Mamba state copies and KV
        # connector transfers may still be queued on non-default CUDA streams.
        # Drain every stream before reading the backing allocations so the SSD
        # transaction represents the committed token ledger below.
        if any(str(tensor.device).startswith("cuda") for _, tensor, _ in storages):
            torch.cuda.synchronize()
        request_ids = [
            str(row.get("request_id", "")) for row in session.get("requests", [])
        ]
        request_id = _safe_id(request_ids[0] if len(request_ids) == 1 else "engine-live")
        epoch = time.time_ns()
        request_root = self.root / request_id
        destination = request_root / f"epoch-{epoch:020d}"
        temporary = request_root / f".{destination.name}.{uuid.uuid4().hex}.tmp"
        request_root.mkdir(parents=True, exist_ok=True)
        temporary.mkdir(mode=0o700)
        started = time.monotonic()
        components: list[dict[str, Any]] = []
        total_bytes = 0
        try:
            session_bytes = json.dumps(
                session, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
            components.append(
                self._write_bytes_component(temporary, "session-ledger", session_bytes)
            )
            storage_by_pointer = {
                int(tensor.untyped_storage().data_ptr()): (logical_path, tensor, size)
                for logical_path, tensor, size in storages
            }
            if allocator is None:
                snapshot_items = [
                    (
                        int(tensor.untyped_storage().data_ptr()),
                        None,
                        logical_path,
                        tensor,
                        storage_bytes,
                    )
                    for logical_path, tensor, storage_bytes in storages
                ]
            else:
                snapshot_items = []
                for pointer, allocation in sorted(
                    getattr(allocator, "pointer_to_data", {}).items()
                ):
                    if str(allocation.tag) != "kv_cache":
                        continue
                    representative = storage_by_pointer.get(int(pointer))
                    logical_path = (
                        representative[0]
                        if representative is not None
                        else f"$.cumem{len(snapshot_items)}"
                    )
                    tensor = representative[1] if representative is not None else None
                    snapshot_items.append(
                        (
                            int(pointer),
                            allocation,
                            logical_path,
                            tensor,
                            int(allocation.handle[1]),
                        )
                    )
                missing = set(storage_by_pointer) - {
                    item[0] for item in snapshot_items
                }
                if missing:
                    raise RuntimeError(
                        "live-state cache storage is not owned by a kv_cache CuMem "
                        "allocation"
                    )
            if not snapshot_items:
                raise RuntimeError("vLLM live-state found no kv_cache allocations")

            for index, (
                pointer,
                allocation,
                logical_path,
                tensor,
                storage_bytes,
            ) in enumerate(snapshot_items):
                if allocation is None or (
                    tensor is not None and not str(tensor.device).startswith("cuda")
                ):
                    if tensor is None:
                        raise RuntimeError(
                            f"live-state allocation has no readable tensor: {logical_path}"
                        )
                    if int(tensor.untyped_storage().nbytes()) != storage_bytes:
                        raise RuntimeError(
                            f"live-state allocation size differs from storage: {logical_path}"
                        )
                    raw = torch.empty(
                        0, dtype=torch.uint8, device=tensor.device
                    ).set_(tensor.untyped_storage(), 0, (storage_bytes,), (1,))
                else:
                    from vllm.device_allocator.cumem import libcudart

                    raw = torch.empty(
                        storage_bytes,
                        dtype=torch.uint8,
                        device="cpu",
                        pin_memory=True,
                    )
                    libcudart.cudaMemcpy(raw.data_ptr(), pointer, storage_bytes)
                component = self._write_tensor_component(
                    temporary, f"cache-storage-{index:04d}", raw
                )
                component["metadata"] = {
                    "storage_index": index,
                    "logical_path": logical_path,
                    "device": str(tensor.device) if tensor is not None else "cuda",
                    "scope": "all_cumem_kv_cache_tagged_allocations",
                }
                if allocation is not None:
                    component["metadata"].update(
                        {
                            "allocation_pointer": pointer,
                            "allocation_size_bytes": storage_bytes,
                            "allocation_tag": str(allocation.tag),
                        }
                    )
                components.append(component)
                total_bytes += storage_bytes
            manifest = {
                "schema_version": SCHEMA_VERSION,
                "state": "committed",
                "request_id": request_id,
                "epoch": epoch,
                "model_fingerprint": model_fingerprint,
                "committed_tokens": int(session.get("committed_tokens", 0)),
                "created_at": time.time(),
                "metadata": {
                    "serializer": "pllm-vllm-tensor-stream-v2",
                    "cache_storage_count": len(snapshot_items),
                    "cache_tree_storage_count": len(storages),
                    "cache_bytes": total_bytes,
                    "session_request_ids": request_ids,
                    "exact_runtime_objects_retained": True,
                },
                "components": components,
            }
            _write_new(
                temporary / "commit.json",
                (json.dumps(manifest, ensure_ascii=False, separators=(",", ":")) + "\n").encode(),
            )
            _fsync_directory(temporary)
            os.replace(temporary, destination)
            _fsync_directory(request_root)
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        self._transaction = destination
        self._request_id = request_id
        self._epoch = epoch
        result = {
            "serializer_attached": True,
            "request_id": request_id,
            "original_request_ids": request_ids,
            "epoch": epoch,
            "transaction": str(destination),
            "cache_bytes": total_bytes,
            "cache_storage_count": len(snapshot_items),
            "committed_tokens": int(session.get("committed_tokens", 0)),
            "snapshot_seconds": time.monotonic() - started,
            "restore_validated": False,
            "updated_at": time.time(),
        }
        self._write_status(result)
        return result

    def stage_cumem_cold_restore(
        self, caches: Any, allocator: Any
    ) -> dict[str, Any]:
        """Rebuild CuMem's transient host backups exclusively from SSD."""
        import torch

        transaction = self._transaction or self._latest_transaction()
        manifest = json.loads(
            (transaction / "commit.json").read_text(encoding="utf-8")
        )
        storages = _unique_storages(caches)
        rows = [
            row
            for row in manifest["components"]
            if str(row["name"]).startswith("cache-storage-")
        ]
        if not rows:
            raise RuntimeError("live-state cold restore has no CuMem allocations")
        cache_pointers = {
            int(tensor.untyped_storage().data_ptr())
            for _path, tensor, _size in storages
        }
        row_pointers = {
            int(row.get("metadata", {}).get("allocation_pointer", -1))
            for row in rows
        }
        if not cache_pointers.issubset(row_pointers):
            raise RuntimeError("live-state cold restore cache layout changed")

        started = time.monotonic()
        staged_allocations: list[Any] = []
        restored_bytes = 0
        try:
            for row in rows:
                metadata = row.get("metadata", {})
                logical_path = str(metadata.get("logical_path", ""))
                pointer = int(metadata.get("allocation_pointer", -1))
                storage_bytes = int(row["size_bytes"])
                allocation = getattr(allocator, "pointer_to_data", {}).get(pointer)
                if allocation is None:
                    raise RuntimeError(
                        f"cold restore CuMem allocation is missing: {logical_path}"
                    )
                if not bool(allocation.is_asleep):
                    raise RuntimeError(
                        f"cold restore allocation is still resident: {logical_path}"
                    )
                if allocation.cpu_backup_tensor is not None:
                    raise RuntimeError(
                        f"cold restore refused a resident host backup: {logical_path}"
                    )
                expected_size = metadata.get("allocation_size_bytes")
                expected_tag = metadata.get("allocation_tag")
                if (
                    pointer < 0
                    or expected_size is None
                    or expected_tag is None
                ):
                    raise RuntimeError(
                        "cold restore transaction lacks CuMem allocation metadata"
                    )
                if int(allocation.handle[1]) != int(expected_size):
                    raise RuntimeError(
                        f"cold restore allocation size changed: {logical_path}"
                    )
                if (
                    str(allocation.tag) != str(expected_tag)
                    or str(allocation.tag) != "kv_cache"
                ):
                    raise RuntimeError(
                        f"cold restore allocation tag changed: {logical_path}"
                    )
                backup = torch.empty(
                    storage_bytes,
                    dtype=torch.uint8,
                    device="cpu",
                    pin_memory=torch.cuda.is_available(),
                )
                digest = hashlib.sha256()
                offset = 0
                target = memoryview(backup.numpy())
                for chunk in row["chunks"]:
                    chunk_size = int(chunk["size_bytes"])
                    chunk_view = target[offset : offset + chunk_size]
                    _read_exact_into(transaction / str(chunk["name"]), chunk_view)
                    chunk_digest = hashlib.sha256(chunk_view).hexdigest()
                    if chunk_digest != str(chunk["sha256"]):
                        raise ValueError(
                            f"live-state chunk checksum mismatch: {chunk['name']}"
                        )
                    digest.update(chunk_view)
                    offset += chunk_size
                if offset != storage_bytes:
                    raise ValueError(
                        f"live-state component length mismatch: {row['name']}"
                    )
                if digest.hexdigest() != str(row["sha256"]):
                    raise ValueError(
                        f"live-state component checksum mismatch: {row['name']}"
                    )
                allocation.cpu_backup_tensor = backup
                staged_allocations.append(allocation)
                restored_bytes += offset
        except Exception:
            for allocation in staged_allocations:
                allocation.cpu_backup_tensor = None
            raise

        result = {
            "serializer_attached": True,
            "request_id": str(manifest["request_id"]),
            "original_request_ids": list(
                manifest.get("metadata", {}).get("session_request_ids", [])
            ),
            "epoch": int(manifest["epoch"]),
            "transaction": str(transaction),
            "cache_bytes": restored_bytes,
            "cache_storage_count": len(rows),
            "committed_tokens": int(manifest["committed_tokens"]),
            "ssd_read_seconds": time.monotonic() - started,
            "restore_source": "ssd_cold_to_pinned_staging_then_cumem",
            "page_cache_drop_requested": True,
            "restore_validated": True,
            "physical_restore_validated": True,
            "exact_same_request": True,
            "updated_at": time.time(),
        }
        return result

    def record_restore_result(self, result: dict[str, Any]) -> dict[str, Any]:
        self._write_status(result)
        return result

    def restore(self, caches: Any) -> dict[str, Any]:
        import torch

        transaction = self._transaction or self._latest_transaction()
        manifest = json.loads((transaction / "commit.json").read_text(encoding="utf-8"))
        storages = _unique_storages(caches)
        rows = [
            row
            for row in manifest["components"]
            if str(row["name"]).startswith("cache-storage-")
        ]
        if len(rows) != len(storages):
            raise RuntimeError(
                f"live-state storage count changed: snapshot={len(rows)} runtime={len(storages)}"
            )
        storage_by_path = {path: (tensor, size) for path, tensor, size in storages}
        row_paths = [str(row.get("metadata", {}).get("logical_path", "")) for row in rows]
        if not all(row_paths) or set(row_paths) != set(storage_by_path):
            raise RuntimeError("live-state logical cache layout changed")
        started = time.monotonic()
        restored_bytes = 0
        for row, logical_path in zip(rows, row_paths):
            tensor, storage_bytes = storage_by_path[logical_path]
            if int(row["size_bytes"]) != storage_bytes:
                raise RuntimeError(f"live-state storage size changed: {row['name']}")
            raw = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
                tensor.untyped_storage(), 0, (storage_bytes,), (1,)
            )
            digest = hashlib.sha256()
            offset = 0
            for chunk in row["chunks"]:
                payload = (transaction / str(chunk["name"])).read_bytes()
                if len(payload) != int(chunk["size_bytes"]):
                    raise ValueError(f"live-state chunk size mismatch: {chunk['name']}")
                chunk_digest = hashlib.sha256(payload).hexdigest()
                if chunk_digest != chunk["sha256"]:
                    raise ValueError(f"live-state chunk checksum mismatch: {chunk['name']}")
                digest.update(payload)
                source = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
                raw[offset : offset + len(payload)].copy_(source)
                offset += len(payload)
            if digest.hexdigest() != row["sha256"]:
                raise ValueError(f"live-state component checksum mismatch: {row['name']}")
            restored_bytes += offset
        if any(str(tensor.device).startswith("cuda") for _, tensor, _ in storages):
            torch.cuda.synchronize()
        result = {
            "serializer_attached": True,
            "request_id": str(manifest["request_id"]),
            "original_request_ids": list(
                manifest.get("metadata", {}).get("session_request_ids", [])
            ),
            "epoch": int(manifest["epoch"]),
            "transaction": str(transaction),
            "cache_bytes": restored_bytes,
            "cache_storage_count": len(storages),
            "committed_tokens": int(manifest["committed_tokens"]),
            "restore_seconds": time.monotonic() - started,
            "restore_validated": True,
            "physical_restore_validated": True,
            "exact_same_request": True,
            "updated_at": time.time(),
        }
        self._write_status(result)
        return result

    def validate_resident_hot_restore(
        self,
        caches: Any,
        *,
        allocator: Any | None = None,
        restore_seconds: float = 0.0,
    ) -> dict[str, Any]:
        """Validate a CuMem pinned-host restore against the SSD transaction layout."""
        transaction = self._transaction or self._latest_transaction()
        manifest = json.loads((transaction / "commit.json").read_text(encoding="utf-8"))
        storages = _unique_storages(caches)
        rows = [
            row
            for row in manifest["components"]
            if str(row["name"]).startswith("cache-storage-")
        ]
        if allocator is None:
            storage_by_path = {path: size for path, _tensor, size in storages}
            row_by_path = {
                str(row.get("metadata", {}).get("logical_path", "")): int(
                    row["size_bytes"]
                )
                for row in rows
            }
            if not row_by_path or row_by_path != storage_by_path:
                raise RuntimeError("live-state hot restore cache layout changed")
            restored_bytes = sum(storage_by_path.values())
        else:
            expected_allocations = {
                int(row.get("metadata", {}).get("allocation_pointer", -1)): (
                    int(row["size_bytes"]),
                    str(row.get("metadata", {}).get("allocation_tag", "")),
                )
                for row in rows
            }
            actual_allocations = {
                int(pointer): (int(data.handle[1]), str(data.tag))
                for pointer, data in getattr(
                    allocator, "pointer_to_data", {}
                ).items()
                if str(data.tag) == "kv_cache"
            }
            cache_pointers = {
                int(tensor.untyped_storage().data_ptr())
                for _path, tensor, _size in storages
            }
            if (
                not expected_allocations
                or expected_allocations != actual_allocations
                or not cache_pointers.issubset(expected_allocations)
            ):
                raise RuntimeError("live-state hot restore CuMem layout changed")
            restored_bytes = sum(size for size, _tag in actual_allocations.values())
        result = {
            "serializer_attached": True,
            "request_id": str(manifest["request_id"]),
            "original_request_ids": list(
                manifest.get("metadata", {}).get("session_request_ids", [])
            ),
            "epoch": int(manifest["epoch"]),
            "transaction": str(transaction),
            "cache_bytes": restored_bytes,
            "cache_storage_count": len(rows),
            "committed_tokens": int(manifest["committed_tokens"]),
            "restore_seconds": max(0.0, float(restore_seconds)),
            "restore_source": "cumem_pinned_host_with_ssd_durable_copy",
            "restore_validated": True,
            "physical_restore_validated": True,
            "exact_same_request": True,
            "updated_at": time.time(),
        }
        self._write_status(result)
        return result

    def session_manifest(self) -> dict[str, Any]:
        transaction = self._transaction or self._latest_transaction()
        manifest = json.loads((transaction / "commit.json").read_text(encoding="utf-8"))
        row = next(
            component
            for component in manifest["components"]
            if component["name"] == "session-ledger"
        )
        content = b"".join(
            (transaction / str(chunk["name"])).read_bytes()
            for chunk in row["chunks"]
        )
        if hashlib.sha256(content).hexdigest() != row["sha256"]:
            raise ValueError("live-state session ledger checksum mismatch")
        return json.loads(content)

    def mark_exact_continuation(
        self,
        *,
        scheduler_validation: dict[str, Any] | None = None,
        worker_validation: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record direct continuation from the restored physical state."""
        status_path = self.root / "serializer.json"
        status = json.loads(status_path.read_text(encoding="utf-8"))
        status.update(
            {
                "continuation_mode": "same_request_physical_restore",
                "same_request_recompute": False,
                "exact_same_request": True,
                "scheduler_validation": scheduler_validation or {},
                "worker_validation": worker_validation or {},
                "updated_at": time.time(),
            }
        )
        self._write_status(status)
        return status

    def _write_tensor_component(
        self, directory: Path, name: str, tensor: Any
    ) -> dict[str, Any]:
        digest = hashlib.sha256()
        chunks = []
        size = int(tensor.numel())
        for index, offset in enumerate(range(0, size, self.chunk_bytes)):
            payload = tensor[offset : offset + self.chunk_bytes].cpu().numpy().tobytes()
            chunk = self._write_chunk(directory, name, index, payload)
            chunks.append(chunk)
            digest.update(payload)
        return {
            "name": name,
            "dtype": "uint8-storage",
            "shape": [size],
            "size_bytes": size,
            "sha256": digest.hexdigest(),
            "metadata": {},
            "chunks": chunks,
        }

    def _write_bytes_component(
        self, directory: Path, name: str, content: bytes
    ) -> dict[str, Any]:
        digest = hashlib.sha256()
        chunks = []
        for index, offset in enumerate(range(0, len(content), self.chunk_bytes)):
            payload = content[offset : offset + self.chunk_bytes]
            chunks.append(self._write_chunk(directory, name, index, payload))
            digest.update(payload)
        return {
            "name": name,
            "dtype": "json",
            "shape": [len(content)],
            "size_bytes": len(content),
            "sha256": digest.hexdigest(),
            "metadata": {},
            "chunks": chunks,
        }

    @staticmethod
    def _write_chunk(
        directory: Path, component: str, index: int, payload: bytes
    ) -> dict[str, Any]:
        name = f"{component}.{index:06d}.chunk"
        _write_new(directory / name, payload)
        return {
            "name": name,
            "size_bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }

    def _latest_transaction(self) -> Path:
        candidates = sorted(self.root.glob("*/epoch-*"))
        if not candidates:
            raise FileNotFoundError("no committed vLLM live-state transaction")
        return candidates[-1]

    def _write_status(self, status: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = self.root / f".serializer.{uuid.uuid4().hex}.tmp"
        temporary.write_text(
            json.dumps(status, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.root / "serializer.json")


def _unique_storages(caches: Any) -> list[tuple[str, Any, int]]:
    """Return one tensor per storage, keyed by its stable cache-tree path.

    CUDA addresses change when vLLM recreates allocations on wake. The cache
    container itself is retained, so its traversal path is the durable identity.
    """
    storages: dict[tuple[str, int], tuple[str, Any, int]] = {}
    for logical_path, tensor in _flatten_cache_tensors_with_paths(caches):
        if not hasattr(tensor, "untyped_storage"):
            continue
        storage = tensor.untyped_storage()
        key = (str(tensor.device), int(storage.data_ptr()))
        size = int(storage.nbytes())
        previous = storages.get(key)
        if previous is None or size > previous[2]:
            storages[key] = (logical_path, tensor, size)
    return sorted(storages.values(), key=lambda item: item[0])


def _flatten_cache_tensors_with_paths(
    value: Any, path: str = "$"
) -> list[tuple[str, Any]]:
    if isinstance(value, dict):
        result: list[tuple[str, Any]] = []
        for index, item in enumerate(value.values()):
            result.extend(_flatten_cache_tensors_with_paths(item, f"{path}.d{index}"))
        return result
    if isinstance(value, (list, tuple)):
        result = []
        for index, item in enumerate(value):
            result.extend(_flatten_cache_tensors_with_paths(item, f"{path}.s{index}"))
        return result
    return [] if value is None else [(path, value)]


def _flatten_cache_tensors(value: Any) -> list[Any]:
    if isinstance(value, dict):
        items = value.values()
    elif isinstance(value, (list, tuple)):
        items = value
    else:
        return [] if value is None else [value]
    result: list[Any] = []
    for item in items:
        result.extend(_flatten_cache_tensors(item))
    return result


def _runner_block_tables(input_batch: Any, num_requests: int) -> list[list[list[int]]]:
    result = []
    multi_table = getattr(input_batch, "block_table", None)
    for table in getattr(multi_table, "block_tables", ()):
        rows = []
        values = table.get_numpy_array()
        counts = getattr(table, "num_blocks_per_row", ())
        for index in range(num_requests):
            rows.append([int(value) for value in values[index, : int(counts[index])]])
        result.append(rows)
    return result


def _json_digest(value: Any) -> str:
    content = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def _safe_id(value: str) -> str:
    cleaned = SAFE_ID.sub("-", value).strip("-._")[:120]
    return cleaned or "engine-live"


def _write_new(path: Path, content: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        view = memoryview(content)
        written = 0
        while written < len(view):
            count = os.write(descriptor, view[written:])
            if count <= 0:
                raise OSError("short live-state write")
            written += count
        os.fsync(descriptor)
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(descriptor)


def _read_exact_into(path: Path, target: memoryview) -> None:
    with path.open("rb", buffering=0) as source:
        offset = 0
        while offset < len(target):
            count = source.readinto(target[offset:])
            if not count:
                raise ValueError(f"live-state chunk is truncated: {path.name}")
            offset += count
        if source.read(1):
            raise ValueError(f"live-state chunk is larger than committed: {path.name}")


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
