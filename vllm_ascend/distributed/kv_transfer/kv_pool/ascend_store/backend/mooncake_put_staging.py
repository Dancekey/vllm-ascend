# SPDX-License-Identifier: Apache-2.0
"""Mooncake PUT-Only (STORE) MTE gather + continuous SDMA staging for Ascend NPU (v6.1.1 Scheme A).

v6.1.1 Hardening (fixing all 2nd-round review blocking items):
1. Fatal MTE stream sync failure (`PutStagingFatalSyncError`):
   - Marks BOTH `_source_kv_unsafe` and `_scratch_unsafe`, pins scratch & copy buffers into
     module-level `_QUARANTINED_BUFFERS` (survives object GC until process teardown),
     and propagates `PutStagingFatalSyncError` out of `MooncakeBackend.put()` and
     `unregister_kv_caches()` / `release_for_recovery()` so source KV is NEVER released
     or reused while MTE completion is unknown.
2. Strict `suspend(unregister=...)` error propagation:
   - Unregister failure (non-zero or exception), stream drain failure, or unknown in-flight
     SDK transfer status (`_scratch_unsafe` on `unregister=True`) RAISES `RuntimeError` so
     `release_for_recovery()` NEVER proceeds to `store.close()` and never orphans registration.
   - Process-level `_QUARANTINED_BUFFERS` holds quarantined tensors even if `Backend`/`Staging`
     instances are destroyed.
3. Read-only trace isolation:
   - `_record_trace()` catches all I/O exceptions, sets `_trace_broken = True` and logs once,
     NEVER altering PUT return values or business control flow.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
from vllm.logger import logger

try:
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import (
        require_aligned_batch_results,
    )
except ImportError:
    def require_aligned_batch_results(op: str, keys: list[str], raw: Any) -> list[int]:
        res = list(raw)
        if len(res) != len(keys):
            raise RuntimeError(f"{op} returned {len(res)} results for {len(keys)} keys")
        return [int(v) for v in res]

try:
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.runtime_config import (
        get_cfg_int,
        get_cfg_str,
    )
except ImportError:
    from runtime_config import get_cfg_int, get_cfg_str


_ALIGNMENT = 8
_MIB = 1 << 20
_DEFAULT_PUT_STAGING_MIB = 48
_COPY_BLOCK_SIZE = 8192
_MAX_INT32 = (1 << 31) - 1
_MAX_INT64 = (1 << 63) - 1
_MAX_SEGMENTS = 65535
_STAGING_OVERHEAD_BYTES = 3 << 20
_SUPPORTED_CONNECTORS = ("AscendStoreConnector", "MooncakeConnectorStoreV1")
_DEFAULT_GLOBAL_SEGMENT_BYTES = 1073741824  # 1.0 GiB (matches MooncakeStoreConfig)
_SIZE_UNIT_RE = re.compile(r"^\s*([\d.]+)\s*(gb|mb|kb|b)?\s*$")
_UNIT_MULT = {"gb": 1024**3, "mb": 1024**2, "kb": 1024, "b": 1}

_KERNEL: Any = None
_KERNEL_READY = False
_KERNEL_LOCK = threading.Lock()

# Process-lifetime quarantine holding tensors whose DMA / MTE completion is unknown
# so Python GC cannot free underlying memory even if Backend/Staging objects are destroyed.
_QUARANTINED_BUFFERS: list[Any] = []
_QUARANTINE_LOCK = threading.Lock()


class PutStagingFatalSyncError(RuntimeError):
    """Unrecoverable error when MTE gather stream completion cannot be verified.

    Source KV buffers may still be read by the NPU copy engine; callers MUST NOT
    treat this as a normal retryable PUT failure and MUST NOT unregister/reuse source KV.
    """


def _quarantine_tensor(buf: Any) -> None:
    if buf is None:
        return
    with _QUARANTINE_LOCK:
        if all(existing is not buf for existing in _QUARANTINED_BUFFERS):
            _QUARANTINED_BUFFERS.append(buf)


@dataclass(frozen=True)
class _MinimalStoreInfo:
    """Pure-Python subset of MooncakeStoreConfig (zero `mooncake` SDK import)."""

    global_segment_size: int
    prefer_alloc_in_same_node: bool
    enable_ssd_offload: bool
    enable_ssd_prefetch: bool
    protocol: str = "ascend"


@dataclass(frozen=True)
class PutStagingDecision:
    """Single source of truth shared by worker budget reservation and MooncakeBackend init."""

    enabled: bool
    capacity_bytes: int
    device_budget_bytes: int
    reason: str
    use_fabric_mem: bool
    use_store_independent_te: bool


@dataclass(frozen=True)
class _PackedTemplate:
    """Immutable persistent scratch layout template (P0-1 & P1-1 safe)."""

    k: int
    layout_sig: tuple[int, ...]
    scratch_base: int
    full_lens: np.ndarray
    packed_dst: np.ndarray
    targets: list[list[int]]
    req_lengths: list[list[int]]
    totals: np.ndarray


@dataclass
class _Plan:
    src_addresses: np.ndarray
    lengths: np.ndarray
    totals: np.ndarray
    template: _PackedTemplate | None = None
    path: str = "fast"


def parse_bool_strict(val: Any, default: bool = False) -> bool:
    """Strict boolean parser: 'false', '0', 'off', 'no', '' -> False (fixes P0-8)."""
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("1", "true", "yes", "on"):
            return True
        if s in ("0", "false", "no", "off", ""):
            return False
        raise ValueError(f"Invalid boolean value for mooncake_put_staging config: {val!r}")
    raise ValueError(f"Unsupported boolean type for mooncake_put_staging config: {type(val).__name__}")


def _parse_segment_size_bytes(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Invalid global_segment_size: {value!r}")
    if isinstance(value, int):
        return value
    if not isinstance(value, str):
        return int(value)
    cleaned = value.strip().lower()
    if not cleaned:
        raise ValueError("global_segment_size cannot be empty")
    m = _SIZE_UNIT_RE.match(cleaned)
    if not m:
        raise ValueError(f"Invalid global_segment_size: {value!r}")
    num = float(m.group(1))
    unit = m.group(2) or "b"
    return int(num * _UNIT_MULT[unit])


def _load_minimal_store_info_from_env() -> _MinimalStoreInfo | None:
    """Pure-Python reader for MOONCAKE_CONFIG_PATH (never imports `mooncake.store`)."""
    cfg_path = os.getenv("MOONCAKE_CONFIG_PATH")
    if not cfg_path:
        return None
    try:
        with open(cfg_path, encoding="utf-8") as fh:
            raw = json.load(fh)
        if not isinstance(raw, dict):
            return None
        env_seg = os.getenv("MOONCAKE_GLOBAL_SEGMENT_SIZE")
        seg_val = env_seg if env_seg is not None else raw.get("global_segment_size", _DEFAULT_GLOBAL_SEGMENT_BYTES)
        return _MinimalStoreInfo(
            global_segment_size=_parse_segment_size_bytes(seg_val),
            prefer_alloc_in_same_node=parse_bool_strict(raw.get("prefer_alloc_in_same_node"), True),
            enable_ssd_offload=parse_bool_strict(raw.get("enable_ssd_offload"), False),
            enable_ssd_prefetch=parse_bool_strict(raw.get("enable_ssd_prefetch"), False),
            protocol=str(raw.get("protocol", "ascend")).strip().lower(),
        )
    except Exception:
        return None


def _get_batch_memcpy_kernel() -> Any:
    """Load real upstream Triton batch_memcpy_kernel gated on HardwareCapability (fail-closed on query error)."""
    global _KERNEL, _KERNEL_READY
    if _KERNEL_READY:
        return _KERNEL
    with _KERNEL_LOCK:
        if not _KERNEL_READY:
            try:
                from vllm_ascend.device.hardware_profile import (
                    HardwareCapability,
                    get_current_hardware_profile,
                )
            except ImportError:
                # Standalone CPU unit test without vllm_ascend package installed
                _KERNEL = None
                _KERNEL_READY = True
                return None
            try:
                if not get_current_hardware_profile().supports(HardwareCapability.TRITON_BATCH_MEMCPY):
                    logger.info("Mooncake PUT staging disabled: hardware lacks TRITON_BATCH_MEMCPY capability.")
                    _KERNEL = None
                    _KERNEL_READY = True
                    return None
            except Exception as exc:
                logger.warning("Mooncake PUT staging disabled: hardware capability check failed (%s).", exc)
                _KERNEL = None
                _KERNEL_READY = True
                return None
            try:
                from vllm_ascend.ops.triton.batch_memcpy import batch_memcpy_kernel

                _KERNEL = batch_memcpy_kernel
            except Exception as exc:
                logger.warning("Mooncake PUT staging disabled because batch_memcpy_kernel is unavailable: %s", exc)
                _KERNEL = None
            _KERNEL_READY = True
    return _KERNEL


def _reset_kernel_cache_for_test() -> None:
    global _KERNEL, _KERNEL_READY
    with _KERNEL_LOCK:
        _KERNEL = None
        _KERNEL_READY = False


def _put_staging_switch_enabled(extra_config: dict[str, Any] | None) -> bool:
    """Single default-OFF switch check with strict bool parsing."""
    raw_env = os.getenv("MC6_PUT_STAGING_ENABLE")
    if raw_env is not None:
        return parse_bool_strict(raw_env, False)
    if not extra_config:
        return False
    return parse_bool_strict(extra_config.get("mooncake_put_staging_enable"), False)


def put_staging_capacity_bytes(extra_config: dict[str, Any] | None) -> int:
    """Resolve PUT staging scratch capacity in bytes (0 when disabled)."""
    if not _put_staging_switch_enabled(extra_config):
        return 0
    raw_env = os.getenv("MC6_PUT_STAGING_MIB")
    if raw_env is not None:
        mib = int(raw_env.strip())
    elif extra_config and extra_config.get("mooncake_put_staging_mib") is not None:
        mib = int(extra_config["mooncake_put_staging_mib"])
    else:
        mib = _DEFAULT_PUT_STAGING_MIB
    if mib < 0:
        raise ValueError(f"mooncake_put_staging_mib must be non-negative, got {mib}.")
    return mib * _MIB


def should_enable_for_topology(
    global_segment_size: int | str,
    prefer_alloc_in_same_node: bool,
) -> tuple[bool, str]:
    """Automatic startup topology decision from mooncake.json."""
    override = os.getenv("MC6_PUT_TOPOLOGY_OVERRIDE", "").strip().lower()
    if override == "force":
        return True, "forced_by_env"
    if override == "off":
        return False, "disabled_by_env"

    seg_bytes = _parse_segment_size_bytes(global_segment_size)
    if seg_bytes == 0:
        return True, "central_or_remote_store(global_segment_size=0)"
    if not prefer_alloc_in_same_node:
        return True, "remote_preferred(prefer_alloc_in_same_node=false)"
    return False, "local_scattered_pool(auto_bypass)"


def _has_qos_priority(extra: dict[str, Any]) -> bool:
    return extra.get("qos_priority") is not None


def _transport_flags(
    extra: dict[str, Any],
    *,
    use_fabric_mem: bool | None = None,
    use_store_independent_te: bool | None = None,
) -> tuple[bool, bool]:
    fab = (os.getenv("ASCEND_ENABLE_USE_FABRIC_MEM", "0") == "1") if use_fabric_mem is None else bool(use_fabric_mem)
    if use_store_independent_te is None:
        has_res_cfg = bool(os.getenv("ASCEND_GLOBAL_RESOURCE_CONFIG", "").strip()) or _has_qos_priority(extra)
        ind_te = has_res_cfg and not fab
    else:
        ind_te = bool(use_store_independent_te) and not fab
    return fab, ind_te


def resolve_put_staging_decision(
    extra_config: dict[str, Any] | None,
    *,
    kv_role: str = "kv_both",
    contribute_memory: bool = True,
    lazy_init: bool = False,
    store_info: Any = None,
    use_fabric_mem: bool | None = None,
    use_store_independent_te: bool | None = None,
    use_dict_setup: bool = False,
) -> PutStagingDecision:
    """Single source of truth for BOTH worker HBM reservation and MooncakeBackend init."""
    extra = extra_config or {}
    fab, ind_te = _transport_flags(
        extra,
        use_fabric_mem=use_fabric_mem,
        use_store_independent_te=use_store_independent_te,
    )

    def _off(reason: str) -> PutStagingDecision:
        return PutStagingDecision(False, 0, 0, reason, fab, ind_te)

    cap = put_staging_capacity_bytes(extra)
    if not cap:
        return _off("switch_off")

    backend_name = str(extra.get("backend", "mooncake")).strip().lower()
    if backend_name != "mooncake":
        return _off(f"unsupported_backend({backend_name})")

    if "_ascend_store_can_put" in extra:
        can_put = parse_bool_strict(extra.get("_ascend_store_can_put"), False)
    else:
        save_decode = parse_bool_strict(extra.get("save_decode_cache"), False)
        can_put = kv_role in ("kv_producer", "kv_both") or save_decode
    if not can_put:
        return _off(f"kv_role_cannot_put({kv_role})")

    if not contribute_memory:
        return _off("scheduler_or_non_contributing_client")
    if parse_bool_strict(extra.get("use_layerwise"), False):
        return _off("layerwise_unsupported")
    if lazy_init:
        return _off("lazy_init_unsupported")
    if use_dict_setup:
        return _off("config_dict_setup_unsupported")

    if not fab and not ind_te:
        return _off("shared_global_te_unsupported")

    info = store_info if store_info is not None else _load_minimal_store_info_from_env()
    if info is None:
        return _off("missing_mooncake_store_config")
    if str(getattr(info, "protocol", "ascend")).strip().lower() != "ascend":
        return _off(f"unsupported_protocol({getattr(info, 'protocol', '')})")
    if parse_bool_strict(getattr(info, "enable_ssd_offload", False), False):
        return _off("ssd_offload_unsupported")
    if parse_bool_strict(getattr(info, "enable_ssd_prefetch", False), False):
        return _off("ssd_prefetch_unsupported")

    topo_ok, topo_reason = should_enable_for_topology(
        getattr(info, "global_segment_size", _DEFAULT_GLOBAL_SEGMENT_BYTES),
        parse_bool_strict(getattr(info, "prefer_alloc_in_same_node", True), True),
    )
    if not topo_ok:
        return _off(topo_reason)

    return PutStagingDecision(
        enabled=True,
        capacity_bytes=cap,
        device_budget_bytes=cap + _STAGING_OVERHEAD_BYTES,
        reason=topo_reason,
        use_fabric_mem=fab,
        use_store_independent_te=ind_te,
    )


def _infer_lazy_init_for_worker(vllm_config: Any, extra: dict[str, Any]) -> bool:
    """Mirror pool_worker.py:_init_backend + mooncake_backend.py:443 lazy_init logic."""
    use_fabric = os.getenv("ASCEND_ENABLE_USE_FABRIC_MEM", "0") == "1"
    if not use_fabric:
        return False
    try:
        from packaging.version import Version
        from vllm_ascend.utils import is_950
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import _get_hdk_version

        is_a5 = is_950()
        hdk_version = None if is_a5 else _get_hdk_version()
        if is_a5 or (hdk_version is not None and hdk_version >= Version("26.1.0")):
            return False
    except Exception:
        return False

    cache_cfg = getattr(vllm_config, "cache_config", None)
    model_cfg = getattr(vllm_config, "model_config", None)
    hf_cfg = getattr(model_cfg, "hf_config", None) if model_cfg is not None else None
    architectures = getattr(hf_cfg, "architectures", None) or []
    cache_dtype = getattr(cache_cfg, "cache_dtype", None) if cache_cfg is not None else None
    use_compress = parse_bool_strict(extra.get("use_compress"), False)
    use_sparse = parse_bool_strict(extra.get("use_sparse"), False)
    packed_c8_path = use_sparse and cache_dtype in ("fp8", "int8")
    return bool(use_compress or packed_c8_path or "Qwen4ExpForConditionalGeneration" in architectures)


def mooncake_put_staging_device_bytes(
    kv_transfer_config: Any,
    store_info: Any = None,
    *,
    vllm_config: Any = None,
) -> int:
    """Device HBM bytes to deduct from KV cache budget during worker initialization."""
    if kv_transfer_config is None:
        return 0
    if isinstance(kv_transfer_config, dict):
        connector = kv_transfer_config.get("kv_connector")
        kv_role = str(kv_transfer_config.get("kv_role", "kv_both"))
        extra = kv_transfer_config.get("kv_connector_extra_config") or {}
    else:
        connector = getattr(kv_transfer_config, "kv_connector", None)
        kv_role = str(getattr(kv_transfer_config, "kv_role", "kv_both"))
        extra = getattr(kv_transfer_config, "kv_connector_extra_config", None) or {}

    if connector == "MultiConnector":
        total = 0
        for child in (extra.get("connectors") or ()):
            if isinstance(child, dict):
                child_cfg = dict(child)
                child_cfg.setdefault("kv_role", kv_role)
            else:
                child_cfg = child
            total += mooncake_put_staging_device_bytes(child_cfg, store_info, vllm_config=vllm_config)
        return total

    if connector not in _SUPPORTED_CONNECTORS:
        return 0

    if not _put_staging_switch_enabled(extra):
        return 0

    lazy_init = _infer_lazy_init_for_worker(vllm_config, extra) if vllm_config is not None else False
    decision = resolve_put_staging_decision(
        extra,
        kv_role=kv_role,
        contribute_memory=True,
        lazy_init=lazy_init,
        store_info=store_info,
    )
    return decision.device_budget_bytes


class MooncakePutStaging:
    """PUT-Only (STORE) MTE gather + continuous SDMA staging buffer (v6.1.1 Scheme A)."""

    def __init__(
        self,
        capacity: int,
        device: int,
        *,
        register_scratch_fn: Callable[[int, int], int] | None = None,
        unregister_scratch_fn: Callable[[int], int] | None = None,
    ) -> None:
        self._capacity = capacity
        self._device = device
        self._register_scratch_fn = register_scratch_fn
        self._unregister_scratch_fn = unregister_scratch_fn
        self._scratch_registered = False

        self._lock = threading.Lock()
        self._disabled = False
        self._source_kv_unsafe = False
        self._scratch_unsafe = False
        self._kernel: Any = None
        self._scratch: torch.Tensor | None = None
        self._host: torch.Tensor | None = None
        self._host_np: np.ndarray | None = None
        self._table: torch.Tensor | None = None
        self._table_stride: int = 0
        self._stream: Any = None
        self._regions: tuple[np.ndarray, np.ndarray] | None = None
        self._raw_regions: dict[int, int] = {}

        # Caches (P0-1 & P1-1 safe)
        self._size_cache: dict[tuple[int, ...], tuple[np.ndarray, int]] = {}
        self._packed_cache: dict[tuple[int, tuple[int, ...]], _PackedTemplate] = {}
        self._col_reg_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._active_table_template: _PackedTemplate | None = None

        self._trace_file: Any = None
        self._trace_broken = False
        self.plan_stats: Counter[str] = Counter()

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def disabled(self) -> bool:
        return self._disabled

    @property
    def source_kv_unsafe(self) -> bool:
        return self._source_kv_unsafe

    @property
    def scratch_unsafe(self) -> bool:
        return self._scratch_unsafe

    def assert_safe_for_kv_unregister(self) -> None:
        if self._source_kv_unsafe:
            raise PutStagingFatalSyncError(
                "Refusing to unregister source KV caches: MTE gather stream sync previously failed."
            )

    def max_blocks_for_block_bytes(self, block_bytes: int) -> int:
        if self._disabled or block_bytes <= 0:
            return 0
        cap_blocks = self._capacity // block_bytes
        max_b = self._max_blocks()
        if max_b > 0:
            cap_blocks = min(cap_blocks, max_b)
        return max(0, cap_blocks)

    def _current_mode(self) -> str:
        return get_cfg_str("put_staging_mode", "MC6_PUT_STAGING_MODE", "fast").lower()

    def _current_tag(self) -> str:
        return get_cfg_str("trace_tag", "MC6_TRACE_TAG", "")

    def _min_blocks(self) -> int:
        return max(1, get_cfg_int("put_min_blocks", "MC6_PUT_MIN_BLOCKS", 2))

    def _max_blocks(self) -> int:
        return max(0, get_cfg_int("put_max_blocks", "MC6_PUT_MAX_BLOCKS", 0))

    def _min_segments(self) -> int:
        return max(1, get_cfg_int("put_min_segments", "MC6_PUT_MIN_SEGMENTS", 64))

    def _clear_layout_caches(self) -> None:
        self._packed_cache.clear()
        self._col_reg_cache.clear()
        self._active_table_template = None

    def register(self, ptrs: list[int], sizes: list[int]) -> None:
        """Record registered NPU KV cache regions and allocate/register scratch buffer."""
        with self._lock:
            for ptr, size in zip(ptrs, sizes):
                if isinstance(ptr, int) and isinstance(size, int) and ptr > 0 and size > 0:
                    self._raw_regions[ptr] = max(self._raw_regions.get(ptr, 0), size)
            self._rebuild_regions()
            if not self._disabled and self._regions is not None:
                self._prepare()

    def _rebuild_regions(self) -> None:
        self._clear_layout_caches()
        if not self._raw_regions:
            self._regions = None
            return
        intervals = sorted((p, p + s) for p, s in self._raw_regions.items())
        merged_s: list[int] = []
        merged_e: list[int] = []
        for s, e in intervals:
            if merged_s and s <= merged_e[-1]:
                merged_e[-1] = max(merged_e[-1], e)
            else:
                merged_s.append(s)
                merged_e.append(e)
        self._regions = (np.asarray(merged_s, dtype=np.int64), np.asarray(merged_e, dtype=np.int64))

    def suspend(self, unregister: bool = False) -> None:
        """Release scratch and copy resources during worker sleep / recovery (v6.1.1 strict failure propagation).

        Raises:
            PutStagingFatalSyncError: if MTE stream cannot be drained or previously failed sync
                (source KV may still be read -> caller MUST NOT unregister source KV or close store).
            RuntimeError: if scratch unregister fails or scratch has unknown in-flight DMA status
                during `unregister=True` recovery (caller MUST NOT proceed to `store.close()`).
        """
        with self._lock:
            self._clear_layout_caches()
            if self._source_kv_unsafe:
                raise PutStagingFatalSyncError(
                    "Cannot suspend PUT staging: previous MTE gather stream sync failed; source KV unsafe."
                )
            if self._scratch_unsafe:
                _quarantine_tensor(self._scratch)
                if unregister:
                    raise RuntimeError(
                        "Refusing to close/recover Mooncake store: PUT staging scratch has unknown in-flight DMA status."
                    )
                # Sleep with quarantined scratch: cannot safely unregister scratch or guarantee clean recovery
                raise RuntimeError(
                    "Refusing to suspend PUT staging: scratch is quarantined after prior transfer failure."
                )

            if self._disabled:
                if unregister:
                    self._raw_regions.clear()
                    self._regions = None
                return

            if not self._release_copy_resources():
                self._disabled = True
                self._source_kv_unsafe = True
                self._scratch_unsafe = True
                _quarantine_tensor(self._scratch)
                raise PutStagingFatalSyncError(
                    "Failed to drain Mooncake PUT copy stream during suspend; refusing KV unregister / store close."
                )

            if self._scratch is not None:
                if self._scratch_registered and self._unregister_scratch_fn is not None:
                    try:
                        ret = int(self._unregister_scratch_fn(int(self._scratch.data_ptr())))
                    except Exception as exc:
                        self._disabled = True
                        self._scratch_unsafe = True
                        _quarantine_tensor(self._scratch)
                        logger.exception("Mooncake PUT staging scratch unregister raised; aborting suspend.")
                        raise RuntimeError(
                            f"Mooncake PUT staging scratch unregister raised: {exc}"
                        ) from exc
                    if ret != 0:
                        self._disabled = True
                        self._scratch_unsafe = True
                        _quarantine_tensor(self._scratch)
                        logger.error("Mooncake PUT staging scratch unregister returned %s; aborting suspend.", ret)
                        raise RuntimeError(
                            f"Mooncake PUT staging scratch unregister failed with code {ret}"
                        )
                self._scratch_registered = False
                self._scratch = None

            if unregister:
                self._raw_regions.clear()
                self._regions = None

    def restore(self) -> None:
        """Re-allocate and re-register scratch buffer after worker wake_up."""
        with self._lock:
            if not self._disabled and self._regions is not None:
                self._prepare()

    def transfer_put(
        self,
        store: Any,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        config: Any,
        *,
        trace_tag: str | None = None,
    ) -> list[int] | None:
        """Execute staged PUT: MTE gather (KV -> scratch) + single continuous SDMA PUT.

        Returns:
            list[int]: Raw Mooncake SDK result codes (len == len(keys)) when staged path executed.
            None: Bypassed cleanly BEFORE touching MTE or Mooncake SDK -> caller runs direct PUT.
        """
        mode = self._current_mode()
        if mode == "off" or self._disabled:
            return None
        if not self._lock.acquire(blocking=False):
            self.plan_stats["bypass_busy"] += 1
            return None
        t0 = time.perf_counter_ns()
        tag = self._current_tag() if trace_tag is None else trace_tag
        submitted = False
        try:
            scratch = self._scratch
            if self._disabled or scratch is None or torch.npu.current_device() != self._device:
                return None
            plan = self._plan_fast(keys, addrs, sizes) if mode == "fast" else self._plan_general(keys, addrs, sizes)
            t1 = time.perf_counter_ns()
            if plan is None:
                if os.getenv("MC6_TRACE_DIR"):
                    self._record_trace({
                        "event": "put_bypass",
                        "tag": tag,
                        "mode": mode,
                        "rank": self._device,
                        "keys": len(keys),
                        "plan_ms": (t1 - t0) / 1e6,
                    })
                return None
            submitted = True
            return self._submit_put(store, keys, plan, config, mode, tag, t0, t1)
        except PutStagingFatalSyncError:
            raise
        except BaseException:
            if submitted:
                self._disable(quarantine_scratch=True)
            raise
        finally:
            self._lock.release()

    def _get_or_build_template(
        self,
        k: int,
        layout_sig: tuple[int, ...],
        lengths_1d: np.ndarray,
        row_total: int,
    ) -> _PackedTemplate:
        assert self._scratch is not None
        base = int(self._scratch.data_ptr())
        cache_key = (k, layout_sig)
        tpl = self._packed_cache.get(cache_key)
        if tpl is not None and tpl.scratch_base == base:
            return tpl
        full_lens = np.tile(lengths_1d, k)
        offsets = np.cumsum(full_lens, dtype=np.int64) - full_lens
        packed_dst = base + offsets
        totals = np.full(k, row_total, dtype=np.int64)
        targets = [[int(base + i * row_total)] for i in range(k)]
        req_lengths = [[int(row_total)] for _ in range(k)]
        tpl = _PackedTemplate(
            k=k,
            layout_sig=layout_sig,
            scratch_base=base,
            full_lens=full_lens,
            packed_dst=packed_dst,
            targets=targets,
            req_lengths=req_lengths,
            totals=totals,
        )
        if len(self._packed_cache) >= 64:
            self._packed_cache.clear()
            self._active_table_template = None
        self._packed_cache[cache_key] = tpl
        return tpl

    def _submit_put(
        self,
        store: Any,
        keys: list[str],
        plan: _Plan,
        config: Any,
        mode: str,
        tag: str,
        t0: int,
        t1: int,
    ) -> list[int]:
        assert self._scratch is not None
        k = len(keys)
        tpl = plan.template
        if tpl is not None:
            src_addrs = plan.src_addresses
            dst_addrs = tpl.packed_dst
            seg_sizes = tpl.full_lens
            targets = tpl.targets
            lengths = tpl.req_lengths
        else:
            src_addrs = plan.src_addresses.ravel()
            seg_sizes = plan.lengths.ravel()
            dst_addrs = int(self._scratch.data_ptr()) + (np.cumsum(seg_sizes, dtype=np.int64) - seg_sizes)
            targets = dst_addrs.reshape(k, -1)[:, :1].tolist()
            lengths = plan.totals[:, None].tolist()
        t2 = time.perf_counter_ns()

        # 1. Gather scattered NPU KV cache segments into contiguous scratch via MTE kernel
        t_h2d, t_launch, t_sync = self._gather_copy(src_addrs, dst_addrs, seg_sizes, template=tpl)
        t3 = time.perf_counter_ns()

        # 2. Submit single continuous-address PUT per key to Mooncake Store
        raw = store.batch_put_from_multi_buffers(keys, targets, lengths, config)
        results = require_aligned_batch_results("Staged PUT", keys, raw)
        t4 = time.perf_counter_ns()

        # P0-6 FIX: Conservative safety — ANY negative SDK code disables staging and quarantines scratch.
        neg_codes = [code for code in results if code < 0]
        if neg_codes:
            self.plan_stats["disabled_neg_code"] += 1
            self._disable(quarantine_scratch=True)

        if os.getenv("MC6_TRACE_DIR"):
            self._record_trace({
                "event": "put_staged",
                "tag": tag,
                "mode": mode,
                "path": plan.path,
                "rank": self._device,
                "keys": k,
                "segs": int(len(seg_sizes)),
                "total_ms": (t4 - t0) / 1e6,
                "plan_ms": (t1 - t0) / 1e6,
                "pack_ms": (t2 - t1) / 1e6,
                "h2d_ms": t_h2d / 1e6,
                "launch_ms": t_launch / 1e6,
                "sync_ms": t_sync / 1e6,
                "copy_ms": (t3 - t2) / 1e6,
                "sdk_ms": (t4 - t3) / 1e6,
                "ok": len(neg_codes) == 0,
                "ok_keys": sum(1 for v in results if v >= 0),
                "neg_codes": neg_codes[:8],
            })
        return results

    def _disable(self, *, quarantine_scratch: bool = True) -> None:
        if quarantine_scratch:
            self._scratch_unsafe = True
            _quarantine_tensor(self._scratch)
        drained = True
        if not self._disabled:
            self._disabled = True
            self._clear_layout_caches()
            drained = self._release_copy_resources()
            if not drained:
                self._source_kv_unsafe = True
            logger.warning("Mooncake PUT staging disabled after transfer failure. Quarantining scratch until process exit.")
        if not drained or self._source_kv_unsafe:
            raise PutStagingFatalSyncError(
                "Cannot drain Mooncake PUT copy stream during disable; source KV may still be read."
            )

    def _release_copy_resources(self) -> bool:
        if self._stream is not None:
            try:
                self._stream.synchronize()
            except Exception:
                _quarantine_tensor(self._host)
                _quarantine_tensor(self._table)
                _quarantine_tensor(self._scratch)
                logger.exception("Cannot drain Mooncake PUT copy stream. Quarantining copy buffers.")
                return False
        self._host = self._host_np = self._table = self._stream = None
        self._table_stride = 0
        self._active_table_template = None
        return True

    def _prepare(self) -> None:
        if self._scratch is not None:
            return
        scratch: torch.Tensor | None = None
        registered = False
        try:
            self._kernel = _get_batch_memcpy_kernel()
            if self._kernel is None:
                self._disabled = True
                return
            device = f"npu:{self._device}"
            scratch = torch.empty(self._capacity, dtype=torch.uint8, device=device)
            if scratch.data_ptr() % _ALIGNMENT != 0:
                raise RuntimeError("Mooncake PUT scratch pointer is not 8-byte aligned.")
            if self._register_scratch_fn is not None:
                ret = int(self._register_scratch_fn(int(scratch.data_ptr()), self._capacity))
                if ret != 0:
                    raise RuntimeError(f"Failed to register PUT staging scratch buffer: ret={ret}")
                registered = True
            self._stream = torch.npu.Stream(device=device)
            self._scratch = scratch
            self._scratch_registered = registered
            self._active_table_template = None
            if self._capacity >= 2 * _COPY_BLOCK_SIZE:
                base = int(scratch.data_ptr())
                self._gather_copy(
                    np.array([base], dtype=np.int64),
                    np.array([base + _COPY_BLOCK_SIZE], dtype=np.int64),
                    np.array([_COPY_BLOCK_SIZE], dtype=np.int64),
                    template=None,
                )
        except Exception as exc:
            logger.warning("Mooncake PUT staging initialization failed; falling back to direct PUT: %s", exc)
            self._disabled = True
            drained = self._release_copy_resources()
            if drained and registered and scratch is not None and self._unregister_scratch_fn is not None:
                try:
                    unreg_ret = int(self._unregister_scratch_fn(int(scratch.data_ptr())))
                    if unreg_ret == 0:
                        self._scratch_registered = False
                        self._scratch = None
                        return
                    logger.warning("Rollback unregister of PUT scratch returned %s; quarantining scratch.", unreg_ret)
                except Exception:
                    logger.exception("Rollback unregister of PUT scratch raised; quarantining scratch.")
                self._scratch = scratch
                self._scratch_registered = True
                self._scratch_unsafe = True
                _quarantine_tensor(scratch)
            elif drained and not registered:
                self._scratch = None
                self._scratch_registered = False
            elif scratch is not None:
                self._scratch = scratch
                self._scratch_registered = registered
                self._scratch_unsafe = True
                _quarantine_tensor(scratch)

    def _ensure_table_buffers(self, stride: int) -> None:
        if self._table is not None and self._table_stride >= stride:
            return
        device = f"npu:{self._device}"
        cap_stride = max(stride, 4096)
        cap_stride = ((cap_stride + 3) // 4) * 4
        total_entries = 3 * cap_stride
        self._host = torch.empty(total_entries, dtype=torch.int64, pin_memory=True)
        self._host_np = self._host.numpy()
        self._table = torch.empty(total_entries, dtype=torch.int64, device=device)
        self._table_stride = cap_stride
        self._active_table_template = None

    def _gather_copy(
        self,
        src_addrs: np.ndarray,
        dst_addrs: np.ndarray,
        sizes: np.ndarray,
        *,
        template: _PackedTemplate | None,
    ) -> tuple[int, int, int]:
        """Gather scattered KV cache (`src_addrs`) into contiguous scratch (`dst_addrs`)."""
        n = int(len(sizes))
        stride = ((n + 3) // 4) * 4
        self._ensure_table_buffers(stride)
        assert self._host is not None and self._host_np is not None and self._table is not None
        assert self._stream is not None and self._kernel is not None

        t0 = time.perf_counter_ns()
        hnp = self._host_np
        src_only = template is not None and self._active_table_template is template
        if src_only:
            hnp[0:n] = src_addrs
            with torch.npu.stream(self._stream):
                self._table[0:n].copy_(self._host[0:n], non_blocking=True)
                rows = self._table[: 3 * stride].view(3, stride)
                t1 = time.perf_counter_ns()
                self._kernel[(n,)](rows[0], rows[1], rows[2], BLOCK_SIZE=_COPY_BLOCK_SIZE)
                t2 = time.perf_counter_ns()
        else:
            hnp[0:n] = src_addrs
            hnp[stride : stride + n] = dst_addrs
            hnp[2 * stride : 2 * stride + n] = sizes
            host_slice = self._host[: 3 * stride]
            with torch.npu.stream(self._stream):
                table_slice = self._table[: 3 * stride]
                table_slice.copy_(host_slice, non_blocking=True)
                rows = table_slice.view(3, stride)
                t1 = time.perf_counter_ns()
                self._kernel[(n,)](rows[0], rows[1], rows[2], BLOCK_SIZE=_COPY_BLOCK_SIZE)
                t2 = time.perf_counter_ns()
            self._active_table_template = template

        try:
            self._stream.synchronize()
        except Exception as exc:
            self._disabled = True
            self._source_kv_unsafe = True
            self._scratch_unsafe = True
            self._clear_layout_caches()
            _quarantine_tensor(self._host)
            _quarantine_tensor(self._table)
            _quarantine_tensor(self._scratch)
            logger.exception("MTE gather stream.synchronize() failed; source KV and scratch quarantined.")
            raise PutStagingFatalSyncError(
                f"MTE gather stream synchronize failed; source KV may still be read: {exc}"
            ) from exc

        t3 = time.perf_counter_ns()
        return t1 - t0, t2 - t1, t3 - t2

    def _record_trace(self, rec: dict[str, Any]) -> None:
        """Strictly isolated read-only trace writer: NEVER raises or alters business flow."""
        if self._trace_broken:
            return
        tdir = os.getenv("MC6_TRACE_DIR")
        if not tdir:
            return
        try:
            if self._trace_file is None:
                os.makedirs(tdir, exist_ok=True)
                self._trace_file = open(
                    os.path.join(tdir, f"put_r{self._device}.jsonl"),
                    "a",
                    encoding="utf-8",
                    buffering=1,
                )
            self._trace_file.write(json.dumps(rec, separators=(",", ":")) + "\n")
        except Exception as exc:
            self._trace_broken = True
            logger.warning("Mooncake PUT staging trace write disabled after I/O error: %s", exc)

    def _plan_fast(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
    ) -> _Plan | None:
        """Fast PUT planner supporting shared registered regions (MLA)."""
        k = len(keys)
        if self._regions is None or k < self._min_blocks():
            self.plan_stats["bypass_min_blocks"] += 1
            return None
        max_b = self._max_blocks()
        if max_b and k > max_b:
            self.plan_stats["bypass_max_blocks"] += 1
            return None
        if k != len(addrs) or k != len(sizes):
            self.plan_stats["bypass_shape"] += 1
            return None

        row0 = sizes[0]
        width = len(row0)
        if width < self._min_segments() or width * k > _MAX_SEGMENTS:
            self.plan_stats["bypass_width"] += 1
            return None

        row0_t = tuple(row0)
        cached_sz = self._size_cache.get(row0_t)
        if cached_sz is None:
            total0 = 0
            for seg_sz in row0:
                if type(seg_sz) is not int or seg_sz <= 0 or (seg_sz & (_ALIGNMENT - 1)) != 0 or seg_sz > _MAX_INT32:
                    self.plan_stats["bypass_size_align"] += 1
                    return None
                total0 += seg_sz
            if total0 > _MAX_INT32:
                self.plan_stats["bypass_gt_2gib"] += 1
                return None
            arr0 = np.asarray(row0, dtype=np.int64)
            if len(self._size_cache) >= 64:
                self._size_cache.clear()
            self._size_cache[row0_t] = (arr0, total0)
            lengths_1d, row_total = arr0, total0
        else:
            lengths_1d, row_total = cached_sz

        if row_total * k > self._capacity:
            if all(len(s) == width and s[0] == row0[0] and s[-1] == row0[-1] for s in sizes[1:]):
                self.plan_stats["bypass_capacity_early"] += 1
                return None

        for i in range(1, k):
            if sizes[i] != row0:
                self.plan_stats["fallback_nonuniform_sizes"] += 1
                return self._plan_general(keys, addrs, sizes)
        if row_total * k > self._capacity:
            self.plan_stats["bypass_capacity"] += 1
            return None
        if len(set(keys)) != k:
            self.plan_stats["bypass_dup_keys"] += 1
            return None
        for a in addrs:
            if len(a) != width:
                self.plan_stats["bypass_addr_width"] += 1
                return None

        n = k * width
        try:
            ptrs = np.fromiter(itertools.chain.from_iterable(addrs), dtype=np.int64, count=n)
        except (OverflowError, ValueError, TypeError):
            self.plan_stats["bypass_addr_cast"] += 1
            return None

        if (ptrs <= 0).any() or (ptrs & (_ALIGNMENT - 1)).any() or (ptrs > _MAX_INT64 - row_total).any():
            self.plan_stats["bypass_align_or_overflow"] += 1
            return None

        ptrs_2d = ptrs.reshape(k, width)

        starts_s, ends_s = self._regions
        reg_key = (width, int(ptrs_2d[0, 0] >> 28))
        col_reg = self._col_reg_cache.get(reg_key)
        if col_reg is not None:
            col_s, col_e = col_reg
            bounds_ok = bool((ptrs_2d >= col_s).all() and (ptrs_2d <= col_e - lengths_1d).all())
        else:
            bounds_ok = False

        if not bounds_ok:
            idx0 = np.searchsorted(starts_s, ptrs_2d[0], side="right") - 1
            if (idx0 < 0).any():
                self.plan_stats["bypass_oob"] += 1
                return None
            col_s = starts_s[idx0]
            col_e = ends_s[idx0]
            if (col_e >= lengths_1d).all() and (ptrs_2d >= col_s).all() and (ptrs_2d <= col_e - lengths_1d).all():
                if len(self._col_reg_cache) >= 16:
                    self._col_reg_cache.clear()
                self._col_reg_cache[reg_key] = (col_s, col_e)
            else:
                self.plan_stats["fallback_multi_region_col"] += 1
                return self._plan_general(keys, addrs, sizes)

        tpl = self._get_or_build_template(k, row0_t, lengths_1d, row_total)
        self.plan_stats["fast_hit"] += 1
        return _Plan(ptrs, tpl.full_lens, tpl.totals, template=tpl, path="fast")

    def _plan_general(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
    ) -> _Plan | None:
        k = len(keys)
        if self._regions is None or k < self._min_blocks() or len(set(keys)) != k:
            return None
        max_b = self._max_blocks()
        if max_b and k > max_b:
            return None
        if k != len(addrs) or k != len(sizes):
            return None
        width = len(sizes[0])
        if width < self._min_segments() or width * k > _MAX_SEGMENTS:
            return None
        if any(len(a) != width or len(s) != width for a, s in zip(addrs, sizes)):
            return None

        totals_py: list[int] = []
        grand_total = 0
        for row_s in sizes:
            rtot = 0
            for seg_sz in row_s:
                if type(seg_sz) is not int or seg_sz <= 0 or (seg_sz & (_ALIGNMENT - 1)) != 0 or seg_sz > _MAX_INT32:
                    return None
                rtot += seg_sz
            if rtot > _MAX_INT32:
                return None
            totals_py.append(rtot)
            grand_total += rtot
        if grand_total > self._capacity:
            return None

        try:
            parts = np.asarray(sizes, dtype=np.int64)
            totals = np.asarray(totals_py, dtype=np.int64)
            ptrs = np.fromiter(itertools.chain.from_iterable(addrs), dtype=np.int64, count=k * width)
        except (OverflowError, ValueError, TypeError):
            return None

        lens = parts.ravel()
        if (ptrs <= 0).any() or ((ptrs | lens) & (_ALIGNMENT - 1)).any():
            return None
        if (ptrs > _MAX_INT64 - lens).any():
            return None
        starts, ends = self._regions
        indices = np.searchsorted(starts, ptrs, side="right") - 1
        if (indices < 0).any() or (ends[indices] < lens).any() or (ptrs > ends[indices] - lens).any():
            return None
        self.plan_stats["general_hit"] += 1
        return _Plan(ptrs.reshape(parts.shape), parts, totals, template=None, path="general")
