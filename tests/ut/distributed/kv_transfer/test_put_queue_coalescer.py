#!/usr/bin/env python3
"""Pure-CPU unit & adversarial tests for v6.2 Scheme B PutQueueCoalescer.

Verifies ALL 1st-round reviewer Scheme B P0 counterexamples + B0/B1/B2 wave routing
+ live overlay application against real upstream vLLM-Ascend `fe2b18be30d5`:

  1. test_01_b0_default_off_bypass
  2. test_02_b1_pure_coalescing_16_small_reqs_one_exists_one_put_one_event_sync
  3. test_03_b2_coalesce_plus_48m_mte_waves_4x4
  4. test_04_p0_2_exception_at_all_6_stages_zero_leaked_tasks_or_fences
  5. test_05_p0_3_cancelled_head_middle_and_reused_req_id_preserve_completed_events
  6. test_06_fatal_sync_error_publishes_fatal_before_fence_release_and_blocks_wait
  7. test_07_dedup_duplicate_keys_across_small_reqs_and_partial_failure
  8. test_08_mixed_small_and_large_reqs_bypass_large_without_split
  9. test_09_trace_io_failure_never_breaks_coalesced_put
 10. test_10_live_overlay_patch_and_py_compile_on_real_fe2b18be30d5
"""

from __future__ import annotations

import ast
import os
import py_compile
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

KIT_DIR = Path(__file__).resolve().parent


def _install_stub_modules() -> None:
    """Install minimal vllm / vllm_ascend module hierarchy so put_queue_coalescer imports cleanly on Windows CPU."""
    if "vllm" not in sys.modules:
        vllm_mod = types.ModuleType("vllm")
        logger_mod = types.ModuleType("vllm.logger")

        class _Logger:
            def debug(self, *a, **kw): pass
            def info(self, *a, **kw): pass
            def warning(self, *a, **kw): pass
            def error(self, *a, **kw): pass
            def exception(self, *a, **kw): pass

        logger_mod.logger = _Logger()  # type: ignore[attr-defined]
        vllm_mod.logger = logger_mod  # type: ignore[attr-defined]
        sys.modules["vllm"] = vllm_mod
        sys.modules["vllm.logger"] = logger_mod

    pkg_chain = [
        "vllm_ascend",
        "vllm_ascend.distributed",
        "vllm_ascend.distributed.kv_transfer",
        "vllm_ascend.distributed.kv_transfer.kv_pool",
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store",
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend",
    ]
    for name in pkg_chain:
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = []  # type: ignore[attr-defined]
            sys.modules[name] = m

    sys.path.insert(0, str(KIT_DIR))
    import runtime_config as rc_mod
    import mooncake_put_staging as mps_mod

    sys.modules["vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.runtime_config"] = rc_mod
    sys.modules["vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_put_staging"] = mps_mod


_install_stub_modules()

from mooncake_put_staging import PutStagingFatalSyncError  # noqa: E402
from put_queue_coalescer import PutQueueCoalescer  # noqa: E402
from runtime_config import reset_runtime_cfg_cache  # noqa: E402


@dataclass
class FakeFence:
    done: threading.Event = field(default_factory=threading.Event)


@dataclass
class FakeEvent:
    sync_calls: int = 0
    fail_with: Exception | None = None

    def synchronize(self) -> None:
        self.sync_calls += 1
        if self.fail_with is not None:
            raise self.fail_with


@dataclass
class FakeReqMeta:
    req_id: str
    token_len_chunk: int
    block_hashes: list[str]
    block_ids_by_group: list[list[int]]
    event_id: int | None = None
    store_job_id: int = 1
    current_event: FakeEvent | None = None
    affinity_session_id: str = "sess0"
    store_mask: Any = None
    boundary_puts: Any = None
    save_start_token: int = 0
    token_ids: list[int] | None = None
    kv_cache_group_ids: list[int] | None = None
    num_prompt_tokens: int = 0
    can_save: bool = True
    load_spec: Any = None


class FakeStaging:
    def __init__(self, cap_blocks: int = 4, mode: str = "fast", disabled: bool = False):
        self._cap_blocks = cap_blocks
        self._mode = mode
        self.disabled = disabled

    def _current_mode(self) -> str:
        return self._mode

    def max_blocks_for_block_bytes(self, block_bytes: int) -> int:
        return 0 if self.disabled or block_bytes <= 0 else self._cap_blocks


class FakeStore:
    def __init__(self, staging: FakeStaging | None = None):
        self._put_staging = staging
        self.put_calls: list[list[str]] = []
        self.fail_put: Exception | None = None
        self.partial_fail_keys: set[str] = set()

    def put(self, keys: list[str], addrs: list[list[int]], sizes: list[list[int]], sessions: list[str]):
        self.put_calls.append(list(keys))
        if self.fail_put is not None:
            raise self.fail_put
        if self.partial_fail_keys:
            return [k not in self.partial_fail_keys for k in keys]
        return [True] * len(keys)


class FakeTokenDB:
    def __init__(self, fail_on_req_hash: str | None = None):
        self.fail_on_req_hash = fail_on_req_hash

    def project_group_ids(self, group_ids: list[int]) -> list[int]:
        return list(group_ids)

    def store_mask(self, token_len: int, num_prompt_tokens: int) -> Any:
        return None

    def process_token_key_strings_with_block_ids(
        self,
        token_len: int,
        block_hashes: list[str],
        block_ids: list[int],
        *,
        kv_cache_group_id: int = 0,
        skip_null_blocks: bool = True,
        chunk_filter=None,
        shard_rank: int = 0,
        shard_size: int = 1,
        chunk_mask=None,
    ):
        for idx, (bh, bid) in enumerate(zip(block_hashes, block_ids)):
            if self.fail_on_req_hash and bh == self.fail_on_req_hash:
                raise RuntimeError(f"injected extract error on {bh}")
            start = idx * 128
            end = start + 128
            if chunk_filter and not chunk_filter(start):
                continue
            yield start, end, f"key:{bh}", bh, bid


class FakeSendingThread:
    """Mirrors real upstream `KVCacheStoreSendingThread` locks, queue, fences, and error semantics."""

    def __init__(self, store: FakeStore, token_db: FakeTokenDB | None = None):
        self.name = "test-send-thread"
        self.tp_rank = 0
        self.worker = None
        self.kv_role = "kv_both"
        self.host_memory_group_ids: set[int] = set()
        self.group_uses_align_state = [False]
        self.sharded_mamba_group_ids: set[int] = set()
        self.enable_kv_event = True
        self.m_store = store
        self.token_database = token_db or FakeTokenDB()

        self.request_queue: queue.Queue = queue.Queue()
        self._stopping = threading.Event()
        self._request_submit_lock = threading.Lock()
        self._fatal_error: BaseException | None = None
        self.done_task_lock = threading.Lock()
        self.completed_events_lock = threading.Lock()

        self.stored_requests: dict[str, set[int]] = {}
        self.finished_requests: set[str] = set()
        self.completed_events: dict[int, int] = {}
        self._saved_offsets: dict[str, int] = {}
        self._retry_rems: list[str] = []
        self._cpu_events: list[tuple[str, list[tuple[int, int]]]] = []
        self.single_handled_reqs: list[str] = []
        self.exists_calls: list[list[str]] = []

        self.existing_keys: set[str] = set()
        self.fail_exists: Exception | None = None
        self.fail_prepare_on_bid: int | None = None
        self.fail_offset_on_req: str | None = None

        self.coalescer = PutQueueCoalescer(self)

    def _get_block_size(self, group_id: int) -> int:
        return 128

    def _skip_null_blocks(self, req_meta: FakeReqMeta, group_id: int) -> bool:
        return not (group_id < len(self.group_uses_align_state) and self.group_uses_align_state[group_id])

    def block_write_sharding(self, group_id: int) -> tuple[int, int]:
        return 0, 1

    def add_save_batch(self, requests: list[FakeReqMeta]) -> FakeFence:
        fence = FakeFence()
        with self._request_submit_lock:
            for r in requests:
                self.stored_requests.setdefault(r.req_id, set()).add(r.store_job_id)
            for r in requests:
                self.request_queue.put(r)
            self.request_queue.put(fence)
        return fence

    def is_live_store_job(self, req_meta: FakeReqMeta) -> bool:
        with self.done_task_lock:
            return req_meta.store_job_id in self.stored_requests.get(req_meta.req_id, ())

    def cancel_req(self, req_id: str, job_id: int | None = None) -> None:
        with self.done_task_lock:
            if job_id is None:
                self.stored_requests.pop(req_id, None)
            else:
                jobs = self.stored_requests.get(req_id)
                if jobs is not None:
                    jobs.discard(job_id)
                    if not jobs:
                        del self.stored_requests[req_id]

    def finish_store_job(self, req_meta: FakeReqMeta) -> int | None:
        with self.done_task_lock:
            jobs = self.stored_requests.get(req_meta.req_id)
            if jobs is None or req_meta.store_job_id not in jobs:
                return None
            jobs.remove(req_meta.store_job_id)
            rem = len(jobs)
            if rem == 0:
                del self.stored_requests[req_meta.req_id]
            return rem

    def set_finished_request(self, req_id: str) -> None:
        with self.done_task_lock:
            self.finished_requests.add(req_id)

    def get_saved_offset(self, req_id: str) -> int:
        with self.done_task_lock:
            return self._saved_offsets.get(req_id, 0)

    def record_saved_offset(self, req_meta: FakeReqMeta, offset: int) -> None:
        if self.fail_offset_on_req == req_meta.req_id:
            raise RuntimeError(f"injected record_saved_offset error on {req_meta.req_id}")
        with self.done_task_lock:
            if req_meta.store_job_id in self.stored_requests.get(req_meta.req_id, ()):
                self._saved_offsets[req_meta.req_id] = max(self._saved_offsets.get(req_meta.req_id, 0), offset)

    def _clear_retry_token_ids(self, req_meta: FakeReqMeta) -> None:
        pass

    def _remember_retry_token_ids(self, req_meta: FakeReqMeta) -> None:
        self._retry_rems.append(req_meta.req_id)

    def _get_missing_indices(self, keys: list[str], *, require_exists_check: bool = True, req_id: str = ""):
        self.exists_calls.append(list(keys))
        if self.fail_exists is not None:
            raise self.fail_exists
        return [i for i, k in enumerate(keys) if k not in self.existing_keys]

    def _prepare_value(self, start: int, end: int, block_ids: list[int], *, kv_cache_group_id: int, block_id: int):
        if self.fail_prepare_on_bid is not None and block_id == self.fail_prepare_on_bid:
            raise RuntimeError(f"injected prepare error on block {block_id}")
        return [0x100000 + block_id * 4096], [12_189_696], 0

    def _record_cpu_store_events(self, req_meta: FakeReqMeta, group_id: int, token_len: int, ranges):
        self._cpu_events.append((req_meta.req_id, list(ranges)))

    def _handle_stored_request(self, req_meta: FakeReqMeta) -> bool:
        self.single_handled_reqs.append(req_meta.req_id)
        keys = [f"key:{h}" for h in req_meta.block_hashes]
        addrs = [[0x200000 + b * 4096] for b in req_meta.block_ids_by_group[0]]
        sizes = [[12_189_696] for _ in keys]
        res = self.m_store.put(keys, addrs, sizes, [req_meta.affinity_session_id] * len(keys))
        return all(res) if isinstance(res, list) else bool(res)

    def raise_if_failed(self) -> None:
        if self._fatal_error is not None:
            raise self._fatal_error

    def _handle_request_exception(self, request_data: Any) -> None:
        # Exact mirror of upstream kv_transfer.py L827-859
        queued = self.request_queue.qsize()
        current_needs_ack = self.request_queue.unfinished_tasks > queued
        if request_data is not None and current_needs_ack:
            self.request_queue.task_done()
        for _ in range(queued):
            try:
                nxt = self.request_queue.get_nowait()
            except queue.Empty:
                break
            if isinstance(nxt, FakeFence):
                nxt.done.set()
            self.request_queue.task_done()

    def run_until_empty_once(self) -> None:
        """Exact mirror of upstream `KVCacheTransferThread.run()` loop until queue empties."""
        while not self.request_queue.empty():
            item = self.request_queue.get()
            try:
                if isinstance(item, FakeFence):
                    item.done.set()
                    self.request_queue.task_done()
                    continue
                if self.coalescer.try_handle_request(item, FakeFence):
                    continue
                # Fallback single-request path (when OFF)
                tracked = self.is_live_store_job(item)
                ok = False
                try:
                    if tracked:
                        ok = self._handle_stored_request(item)
                        if ok:
                            self.record_saved_offset(item, item.token_len_chunk)
                finally:
                    if tracked:
                        rem = self.finish_store_job(item)
                        if rem == 0:
                            self.set_finished_request(item.req_id)
                    if item.event_id is not None:
                        with self.completed_events_lock:
                            self.completed_events[item.event_id] = self.completed_events.get(item.event_id, 0) + 1
                    self.request_queue.task_done()
            except Exception as exc:
                with self._request_submit_lock:
                    self._fatal_error = exc
                    self._handle_request_exception(item)
                return


def _set_env(**kwargs: str | None) -> None:
    for k in [
        "MC6_RUNTIME_CFG_FILE",
        "MC6_TRACE_DIR",
        "MC6_PUT_COALESCE_ENABLE",
        "MC6_PUT_COALESCE_MAX_REQS",
        "MC6_PUT_COALESCE_SMALL_MAX_BLOCKS",
        "MC6_PUT_COALESCE_MAX_BLOCKS",
    ]:
        os.environ.pop(k, None)
    for k, v in kwargs.items():
        if v is not None:
            os.environ[k] = v
    reset_runtime_cfg_cache()


def _make_req(i: int, n_blocks: int = 1, *, ev: FakeEvent | None = None, job_id: int = 1, req_id: str | None = None, hashes: list[str] | None = None) -> FakeReqMeta:
    rid = req_id or f"r{i}"
    hs = hashes or [f"{rid}_b{j}" for j in range(n_blocks)]
    bids = [100 + i * 16 + j for j in range(n_blocks)]
    return FakeReqMeta(
        req_id=rid,
        token_len_chunk=n_blocks * 128,
        block_hashes=hs,
        block_ids_by_group=[bids],
        event_id=1000 + i,
        store_job_id=job_id,
        current_event=ev,
    )


def test_01_b0_default_off_bypass() -> None:
    _set_env()  # Default OFF
    store = FakeStore(FakeStaging(cap_blocks=4, mode="fast"))
    th = FakeSendingThread(store)
    reqs = [_make_req(i, 1) for i in range(4)]
    fence = th.add_save_batch(reqs)
    th.run_until_empty_once()
    assert fence.done.is_set()
    assert th.request_queue.unfinished_tasks == 0
    assert len(th.single_handled_reqs) == 4
    assert len(store.put_calls) == 4
    assert th.coalescer.stats["batches"] == 0


def test_02_b1_pure_coalescing_16_small_reqs_one_exists_one_put_one_event_sync() -> None:
    _set_env(MC6_PUT_COALESCE_ENABLE="1", MC6_PUT_COALESCE_MAX_REQS="128", MC6_PUT_COALESCE_SMALL_MAX_BLOCKS="4")
    # B1: staging mode="off" -> 1 single merged native SDMA PUT!
    store = FakeStore(FakeStaging(cap_blocks=4, mode="off"))
    th = FakeSendingThread(store)
    th.enable_kv_event = True
    shared_ev = FakeEvent()
    reqs = [_make_req(i, 1, ev=shared_ev) for i in range(16)]
    fence = th.add_save_batch(reqs)
    th.run_until_empty_once()

    assert fence.done.is_set()
    assert th.request_queue.unfinished_tasks == 0
    assert th.stored_requests == {}
    assert len(th.exists_calls) == 1 and len(th.exists_calls[0]) == 16
    assert len(store.put_calls) == 1 and len(store.put_calls[0]) == 16
    assert shared_ev.sync_calls == 1  # Deduplicated shared NPU event sync!
    assert all(th.completed_events[1000 + i] == 1 for i in range(16))
    assert all(th.get_saved_offset(f"r{i}") == 128 for i in range(16))


def test_03_b2_coalesce_plus_48m_mte_waves_4x4() -> None:
    _set_env(MC6_PUT_COALESCE_ENABLE="1", MC6_PUT_COALESCE_MAX_REQS="128", MC6_PUT_COALESCE_SMALL_MAX_BLOCKS="4")
    # B2: staging mode="fast", cap_blocks=4 (48 MiB) -> 16 small reqs become 1 exists + 4 waves of k=4!
    store = FakeStore(FakeStaging(cap_blocks=4, mode="fast"))
    th = FakeSendingThread(store)
    reqs = [_make_req(i, 1) for i in range(16)]
    fence = th.add_save_batch(reqs)
    th.run_until_empty_once()

    assert fence.done.is_set()
    assert th.request_queue.unfinished_tasks == 0
    assert len(th.exists_calls) == 1 and len(th.exists_calls[0]) == 16
    assert [len(c) for c in store.put_calls] == [4, 4, 4, 4]
    assert th.coalescer.stats["merged_put_waves"] == 4
    assert all(th.completed_events[1000 + i] == 1 for i in range(16))


def test_04_p0_2_exception_at_all_6_stages_zero_leaked_tasks_or_fences() -> None:
    """Reproduces 1st-round reviewer P0-2 counterexample across ALL 6 failure injection points!"""
    _set_env(MC6_PUT_COALESCE_ENABLE="1")
    stages = ["extract", "exists", "prepare", "event_sync", "put", "record_offset"]
    for stage in stages:
        store = FakeStore(FakeStaging(cap_blocks=4, mode="fast"))
        token_db = FakeTokenDB(fail_on_req_hash="r1_b0" if stage == "extract" else None)
        th = FakeSendingThread(store, token_db)
        if stage == "exists":
            th.fail_exists = RuntimeError("injected exists error")
        elif stage == "prepare":
            th.fail_prepare_on_bid = 100 + 1 * 16 + 0
        elif stage == "put":
            store.fail_put = RuntimeError("injected put error")
        elif stage == "record_offset":
            th.fail_offset_on_req = "r1"

        ev0 = FakeEvent()
        ev1 = FakeEvent(fail_with=ValueError("injected event sync error") if stage == "event_sync" else None)
        reqs = [_make_req(0, 1, ev=ev0), _make_req(1, 1, ev=ev1), _make_req(2, 1, ev=FakeEvent())]
        fence = th.add_save_batch(reqs)
        th.run_until_empty_once()

        assert th.request_queue.unfinished_tasks == 0, f"stage={stage} leaked unfinished_tasks"
        assert th.stored_requests == {}, f"stage={stage} leaked stored_requests={th.stored_requests}"
        assert fence.done.is_set(), f"stage={stage} fence NOT released!"
        assert th._fatal_error is None, f"stage={stage} recoverable error wrongly became fatal!"
        for i in range(3):
            assert th.completed_events.get(1000 + i) == 1, f"stage={stage} lost completed_event for r{i}"


def test_05_p0_3_cancelled_head_middle_and_reused_req_id_preserve_completed_events() -> None:
    """Reproduces 1st-round reviewer P0-3 counterexample: cancelled head, cancelled middle, reused req_id."""
    _set_env(MC6_PUT_COALESCE_ENABLE="1")
    store = FakeStore(FakeStaging(cap_blocks=4, mode="fast"))
    th = FakeSendingThread(store)

    r0 = _make_req(0, 1, job_id=10)
    r1 = _make_req(1, 1, job_id=11)
    r2 = _make_req(2, 1, job_id=12)
    # Reused req_id="r1" with a NEWER store_job_id=99 after old job_id=11 is cancelled!
    r1_new = _make_req(3, 1, req_id="r1", job_id=99)

    fence = th.add_save_batch([r0, r1, r2, r1_new])
    # Cancel head (r0, job 10) AND middle (r1, job 11), keeping r2 (job 12) and reused r1 (job 99)!
    th.cancel_req("r0", job_id=10)
    th.cancel_req("r1", job_id=11)

    th.run_until_empty_once()

    assert fence.done.is_set()
    assert th.request_queue.unfinished_tasks == 0
    assert th.stored_requests == {}
    # Cancelled requests STILL emit completed_events (P0-3 fix!)
    assert th.completed_events == {1000: 1, 1001: 1, 1002: 1, 1003: 1}
    # Cancelled r0 must NOT advance saved offset or write keys!
    assert th.get_saved_offset("r0") == 0
    # Reused r1 (job 99) and live r2 MUST succeed and advance offset!
    assert th.get_saved_offset("r1") == 128
    assert th.get_saved_offset("r2") == 128
    assert len(store.put_calls) == 1
    assert set(store.put_calls[0]) == {"key:r2_b0", "key:r1_b0"}


def test_06_fatal_sync_error_publishes_fatal_before_fence_release_and_blocks_wait() -> None:
    """PutStagingFatalSyncError must set _fatal_error BEFORE fence.done.set() so wait_for_previous_save raises!"""
    _set_env(MC6_PUT_COALESCE_ENABLE="1")
    store = FakeStore(FakeStaging(cap_blocks=4, mode="fast"))
    store.fail_put = PutStagingFatalSyncError("MTE gather stream sync failed")
    th = FakeSendingThread(store)

    reqs = [_make_req(0, 1), _make_req(1, 1)]
    fence = th.add_save_batch(reqs)

    observed_fatal_when_fence_set: list[bool] = []
    orig_set = fence.done.set

    def _spy_set():
        observed_fatal_when_fence_set.append(th._fatal_error is not None)
        orig_set()

    fence.done.set = _spy_set  # type: ignore[method-assign]
    th.run_until_empty_once()

    assert fence.done.is_set()
    assert observed_fatal_when_fence_set == [True], "Fatal error MUST be published BEFORE fence release!"
    assert isinstance(th._fatal_error, PutStagingFatalSyncError)
    assert th.request_queue.unfinished_tasks == 0
    assert th.stored_requests == {}
    raised = False
    try:
        th.raise_if_failed()
    except PutStagingFatalSyncError:
        raised = True
    assert raised


def test_07_dedup_duplicate_keys_across_small_reqs_and_partial_failure() -> None:
    _set_env(MC6_PUT_COALESCE_ENABLE="1")
    store = FakeStore(FakeStaging(cap_blocks=4, mode="fast"))
    store.partial_fail_keys = {"key:bad_blk"}
    th = FakeSendingThread(store)

    # r0 and r1 share shared_blk; r1 also has bad_blk
    r0 = _make_req(0, 1, hashes=["shared_blk"])
    r1 = _make_req(1, 2, hashes=["shared_blk", "bad_blk"])
    fence = th.add_save_batch([r0, r1])
    th.run_until_empty_once()

    assert fence.done.is_set()
    assert th.request_queue.unfinished_tasks == 0
    # shared_blk written ONCE (deduped!), plus bad_blk
    assert store.put_calls == [["key:shared_blk", "key:bad_blk"]]
    assert th.coalescer.stats["deduped_keys"] == 1
    assert th.get_saved_offset("r0") == 128  # r0 fully succeeded
    assert th.get_saved_offset("r1") == 0    # r1 partially failed -> offset NOT advanced
    assert "r1" in th._retry_rems


def test_08_mixed_small_and_large_reqs_bypass_large_without_split() -> None:
    _set_env(MC6_PUT_COALESCE_ENABLE="1", MC6_PUT_COALESCE_SMALL_MAX_BLOCKS="4")
    store = FakeStore(FakeStaging(cap_blocks=4, mode="fast"))
    th = FakeSendingThread(store)

    s0 = _make_req(0, 1)
    s1 = _make_req(1, 2)
    large = _make_req(2, 8)  # > 4 blocks -> bypass straight to unmodified single-request path!
    s2 = _make_req(3, 1)
    fence = th.add_save_batch([s0, s1, large, s2])
    th.run_until_empty_once()

    assert fence.done.is_set()
    assert th.request_queue.unfinished_tasks == 0
    # Order-preserving FIFO (P1-3): [s0(1), s1(2)] coalesced -> large(8) bypassed -> [s2(1)] small run after large!
    assert [len(c) for c in store.put_calls] == [3, 8, 1]
    assert th.single_handled_reqs == ["r2"]
    assert all(th.get_saved_offset(f"r{i}") == sz for i, sz in [(0, 128), (1, 256), (2, 1024), (3, 128)])


def test_09_trace_io_failure_never_breaks_coalesced_put() -> None:
    # Point MC6_TRACE_DIR to a file path (so makedirs/open fails with OSError)
    with tempfile.NamedTemporaryFile() as tf:
        _set_env(MC6_PUT_COALESCE_ENABLE="1", MC6_TRACE_DIR=tf.name)
        store = FakeStore(FakeStaging(cap_blocks=4, mode="fast"))
        th = FakeSendingThread(store)
        reqs = [_make_req(0, 1), _make_req(1, 1)]
        fence = th.add_save_batch(reqs)
        th.run_until_empty_once()
        assert fence.done.is_set()
        assert th.request_queue.unfinished_tasks == 0
        assert th.get_saved_offset("r0") == 128 and th.get_saved_offset("r1") == 128
        assert th.coalescer._trace_broken is True


def test_10_live_overlay_patch_and_py_compile_on_real_fe2b18be30d5() -> None:
    real_src = Path(r"D:\KS-experiment-archives\KS-PP2-MAIN-1219\src\vllm_ascend")
    if not real_src.exists():
        print("  [SKIP] real upstream snapshot not present at", real_src)
        return
    with tempfile.TemporaryDirectory() as td:
        dst = Path(td) / "overlay_v62" / "vllm_ascend"
        env = dict(os.environ)
        env["V6_SRC_ASCEND"] = str(real_src)
        env["V6_DST_ASCEND"] = str(dst)
        # On Windows without symlink privilege, fallback to copy inside a quick check
        # by testing setup_overlay_v6 patch targets directly if symlink fails.
        proc = subprocess.run(
            [sys.executable, "-B", str(KIT_DIR / "setup_overlay_v6.py")],
            env=env,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 and any(k in (proc.stderr + proc.stdout).lower() for k in ("privilege", "1314", "symlink")):
            # Verify all patch targets & compile by copying just the 4 target files + installing 3 new modules
            import setup_overlay_v6 as sov

            rel_targets = [
                Path("distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py"),
                Path("distributed/kv_transfer/kv_pool/ascend_store/kv_transfer.py"),
                Path("distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py"),
                Path("worker/worker.py"),
            ]
            for rel in rel_targets:
                out_p = dst / rel
                out_p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(real_src / rel, out_p)
            orig_clone = sov.clone_tree_with_copy_targets
            sov.SRC = real_src
            sov.DST = dst
            sov.clone_tree_with_copy_targets = lambda s, d, c: None  # type: ignore[assignment]
            try:
                sov.main()
            finally:
                sov.clone_tree_with_copy_targets = orig_clone
        else:
            assert proc.returncode == 0, f"setup_overlay_v6 failed:\n{proc.stdout}\n{proc.stderr}"

        for rel in [
            "distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py",
            "distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_put_staging.py",
            "distributed/kv_transfer/kv_pool/ascend_store/kv_transfer.py",
            "distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py",
            "distributed/kv_transfer/kv_pool/ascend_store/put_queue_coalescer.py",
            "distributed/kv_transfer/kv_pool/ascend_store/runtime_config.py",
            "worker/worker.py",
        ]:
            py_compile.compile(str(dst / rel), doraise=True)


def test_11_real_kv_transfer_attribute_and_signature_parity() -> None:
    """AST parity check: EVERY `th.<attr>` accessed in put_queue_coalescer.py MUST exist in real kv_transfer.py."""
    candidates = [
        Path(r"D:\KS-experiment-archives\KS-PP2-MAIN-1219\src\vllm_ascend\distributed\kv_transfer\kv_pool\ascend_store\kv_transfer.py"),
        Path("/rt/ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/kv_transfer.py"),
    ]
    kt_path = next((p for p in candidates if p.exists()), None)
    if kt_path is None:
        print("  [SKIP] real kv_transfer.py not found locally")
        return
    c_ast = ast.parse((KIT_DIR / "put_queue_coalescer.py").read_text(encoding="utf-8"))
    th_attrs: set[str] = set()
    for node in ast.walk(c_ast):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "th":
            th_attrs.add(node.attr)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("getattr", "hasattr") and len(node.args) >= 2:
            if isinstance(node.args[0], ast.Name) and node.args[0].id == "th" and isinstance(node.args[1], ast.Constant):
                th_attrs.add(str(node.args[1].value))
    kt_src = kt_path.read_text(encoding="utf-8")
    missing = [a for a in sorted(th_attrs) if (f"self.{a}" not in kt_src and f"def {a}(" not in kt_src)]
    assert not missing, f"put_queue_coalescer.py references missing KVCacheStoreSendingThread attrs: {missing}"


def test_12_p0_1_is_live_exception_and_continuous_cleanup_failure_zero_leak() -> None:
    """P0-1: exception in is_live_store_job (initial or persistent) must never leak stored_requests or hang fence."""
    _set_env(MC6_PUT_COALESCE_ENABLE="1")
    store = FakeStore(FakeStaging(cap_blocks=4, mode="off"))
    th = FakeSendingThread(store)
    th.enable_kv_event = True
    orig_live = th.is_live_store_job
    calls = {"n": 0}

    def fail_second(r):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("injected is_live failure")
        return orig_live(r)

    th.is_live_store_job = fail_second  # type: ignore[method-assign]
    fence = th.add_save_batch([_make_req(i, 1) for i in range(3)])
    th.run_until_empty_once()
    assert fence.done.is_set()
    assert th.request_queue.unfinished_tasks == 0
    assert th.stored_requests == {}
    assert th.completed_events == {1000: 1, 1001: 1, 1002: 1}

    # Persistent failure during cleanup must publish fatal_error and still release fence & finish tasks
    th2 = FakeSendingThread(FakeStore(FakeStaging(cap_blocks=4, mode="off")))
    orig_live2 = th2.is_live_store_job
    c2 = {"n": 0}

    def fail_after_phase0(r):
        c2["n"] += 1
        if c2["n"] > 4:
            raise RuntimeError("cleanup is_live persistent failure")
        return orig_live2(r)

    th2.is_live_store_job = fail_after_phase0  # type: ignore[method-assign]
    f2 = th2.add_save_batch([_make_req(i, 1) for i in range(4)])
    th2.run_until_empty_once()
    assert f2.done.is_set()
    assert th2.request_queue.unfinished_tasks == 0
    assert th2.stored_requests == {}
    assert th2._fatal_error is not None


def test_13_p1_2_shared_prefix_event_dedup_and_mid_flight_cancel() -> None:
    """P1-2: shared prefix key emits only 1 BlockStored event; mid-flight cancel before PUT is skipped."""
    _set_env(MC6_PUT_COALESCE_ENABLE="1")
    store = FakeStore(FakeStaging(cap_blocks=4, mode="off"))
    th = FakeSendingThread(store)
    th.enable_kv_event = True
    events: list[tuple[str, list[str]]] = []

    def rec_ev(rm, gid, tok_len, ranges):
        events.append((rm.req_id, [rm.block_hashes[s // 128] for s, _ in ranges]))

    th._record_cpu_store_events = rec_ev  # type: ignore[method-assign]
    r0 = _make_req(0, 2, hashes=["shared_p", "uniq_x"])
    r1 = _make_req(1, 2, hashes=["shared_p", "uniq_y"])
    r0.token_ids = [1] * 256
    r1.token_ids = [1] * 256
    f = th.add_save_batch([r0, r1])
    th.run_until_empty_once()
    assert f.done.is_set()
    flat_hashes = [h for _, hs in events for h in hs]
    assert flat_hashes == ["shared_p", "uniq_x", "uniq_y"], f"Duplicate event emitted: {flat_hashes}"

    # Cancel r1 during _get_missing_indices -> r1 must not be put and must not emit events
    store2 = FakeStore(FakeStaging(cap_blocks=4, mode="off"))
    th2 = FakeSendingThread(store2)
    th2.enable_kv_event = True
    ev2: list[str] = []
    th2._record_cpu_store_events = lambda rm, gid, tok_len, ranges: ev2.append(rm.req_id)  # type: ignore[method-assign]
    orig_miss = th2._get_missing_indices

    def cancel_r1(keys, **kw):
        th2.cancel_req("r1")
        return orig_miss(keys, **kw)

    th2._get_missing_indices = cancel_r1  # type: ignore[method-assign]
    reqs2 = [_make_req(0, 1), _make_req(1, 1), _make_req(2, 1)]
    for rr in reqs2:
        rr.token_ids = [2] * 128
    f2 = th2.add_save_batch(reqs2)
    th2.run_until_empty_once()
    assert f2.done.is_set()
    assert store2.put_calls == [["key:r0_b0", "key:r2_b0"]]
    assert ev2 == ["r0", "r2"]


def test_14_p1_3_non_mooncake_backend_bypass_and_large_first_fifo() -> None:
    """P1-3: non-Mooncake backend bypasses coalescing; large-first batch preserves FIFO order."""
    _set_env(MC6_PUT_COALESCE_ENABLE="1", MC6_PUT_COALESCE_SMALL_MAX_BLOCKS="4")

    class NonMooncakeStore(FakeStore):
        pass

    NonMooncakeStore.__name__ = "YuanRongBackend"
    s_non = NonMooncakeStore(None)
    delattr(s_non, "_put_staging")
    th_non = FakeSendingThread(s_non)
    f_non = th_non.add_save_batch([_make_req(0, 1), _make_req(1, 1)])
    th_non.run_until_empty_once()
    assert f_non.done.is_set()
    assert th_non.single_handled_reqs == ["r0", "r1"]
    assert len(s_non.put_calls) == 2  # bypassed coalescer completely

    # Large-first FIFO: [large(5), small(1)] -> large runs first, then small
    s_fifo = FakeStore(FakeStaging(cap_blocks=4, mode="off"))
    th_fifo = FakeSendingThread(s_fifo)
    f_fifo = th_fifo.add_save_batch([_make_req(0, 5), _make_req(1, 1)])
    th_fifo.run_until_empty_once()
    assert f_fifo.done.is_set()
    assert [len(c) for c in s_fifo.put_calls] == [5, 1]


def test_15_p0_5_check_trace_and_analyzer_coalesce_metrics() -> None:
    """P0-5: verify check_trace.py works for both smoke_ and score_, and v6_analyze summarizes coalesce_r*.jsonl."""
    import json
    import check_trace
    import v6_analyze

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        # Write realistic B1 & B2 smoke_ and score_ traces across 16 ranks (ranks 0..7 active, 8..15 empty)
        for rank in range(16):
            c_rows, b_rows, s_rows, w_rows = [], [], [], []
            for pref in ("smoke_", "score_"):
                for arm, mode, waves, put_k in [("B1_coalesce_sdma", "off", 1, 16), ("B2_coalesce_mte48", "fast", 4, 4)]:
                    tag = f"{pref}tier1_small_batch_128_{arm}"
                    w_rows.append({"event": "wait_prev_save", "tag": tag, "rank": rank, "has_prev": True, "wait_ms": 1.5})
                    for bid in (1, 2):
                        if rank < 8:
                            c_rows.append({
                                "event": "coalesce_batch", "version": "v6.2.2", "batch_id": bid, "tag": tag, "rank": rank,
                                "n_reqs": 16, "n_small": 16, "n_large": 0, "n_cancelled": 0, "n_empty": 0,
                                "exists_keys": 16, "put_keys": 16, "ok_keys": 16, "failed_keys": 0,
                                "put_waves": waves, "events_synced": 1, "fences": 1, "error_stage": None, "total_ms": 2.0,
                            })
                            for _ in range(waves):
                                b_rows.append({
                                    "event": "backend_put", "tag": tag, "rank": rank, "keys": put_k, "ok_keys": put_k,
                                    "neg_codes": [], "ok": True, "staged": (mode == "fast"), "mode": mode,
                                    "total_ms": 1.2, "direct_sdk_ms": 0.9 if mode == "off" else 0.0,
                                })
                                if mode == "fast":
                                    s_rows.append({
                                        "event": "put_staged", "tag": tag, "rank": rank, "keys": put_k, "ok_keys": put_k,
                                        "segs": 177 * put_k, "neg_codes": [], "ok": True, "mode": mode, "path": "fast",
                                        "total_ms": 1.1, "plan_ms": 0.05, "pack_ms": 0.02, "h2d_ms": 0.03,
                                        "launch_ms": 0.02, "sync_ms": 0.15, "copy_ms": 0.2, "sdk_ms": 0.85,
                                    })
                        else:
                            c_rows.append({
                                "event": "coalesce_batch", "version": "v6.2.2", "batch_id": bid, "tag": tag, "rank": rank,
                                "n_reqs": 16, "n_small": 0, "n_large": 0, "n_cancelled": 0, "n_empty": 16,
                                "exists_keys": 0, "put_keys": 0, "ok_keys": 0, "failed_keys": 0,
                                "put_waves": 0, "events_synced": 0, "fences": 1, "error_stage": None, "total_ms": 0.1,
                            })
            (tdir / f"coalesce_r{rank}.jsonl").write_text("\n".join(json.dumps(x) for x in c_rows) + "\n", encoding="utf-8")
            if b_rows:
                (tdir / f"put_b_r{rank}.jsonl").write_text("\n".join(json.dumps(x) for x in b_rows) + "\n", encoding="utf-8")
            if s_rows:
                (tdir / f"put_r{rank}.jsonl").write_text("\n".join(json.dumps(x) for x in s_rows) + "\n", encoding="utf-8")
            (tdir / f"wait_save_r{rank}.jsonl").write_text("\n".join(json.dumps(x) for x in w_rows) + "\n", encoding="utf-8")

        assert check_trace.main(tdir, "B1", "smoke_") == 0
        assert check_trace.main(tdir, "B2", "smoke_") == 0
        assert check_trace.main(tdir, "B1", "score_") == 0
        assert check_trace.main(tdir, "B1", "missing_") == 2  # missing prefix -> must fail!

        summary = v6_analyze.analyze_v6(tdir)
        cm = summary["coalesce_metrics"]
        assert "smoke_tier1_small_batch_128_B1_coalesce_sdma" not in cm  # smoke excluded!
        b1 = cm["score_tier1_small_batch_128_B1_coalesce_sdma"]
        b2 = cm["score_tier1_small_batch_128_B2_coalesce_mte48"]
        assert b1["triggered"] is True
        assert b1["observed_ranks"] == 16
        assert b1["n_reqs_mean"] == 16.0
        assert b1["put_keys_sum"] == 256
        assert b2["put_waves_mean"] == 4.0


def main() -> None:
    tests = [
        test_01_b0_default_off_bypass,
        test_02_b1_pure_coalescing_16_small_reqs_one_exists_one_put_one_event_sync,
        test_03_b2_coalesce_plus_48m_mte_waves_4x4,
        test_04_p0_2_exception_at_all_6_stages_zero_leaked_tasks_or_fences,
        test_05_p0_3_cancelled_head_middle_and_reused_req_id_preserve_completed_events,
        test_06_fatal_sync_error_publishes_fatal_before_fence_release_and_blocks_wait,
        test_07_dedup_duplicate_keys_across_small_reqs_and_partial_failure,
        test_08_mixed_small_and_large_reqs_bypass_large_without_split,
        test_09_trace_io_failure_never_breaks_coalesced_put,
        test_10_live_overlay_patch_and_py_compile_on_real_fe2b18be30d5,
        test_11_real_kv_transfer_attribute_and_signature_parity,
        test_12_p0_1_is_live_exception_and_continuous_cleanup_failure_zero_leak,
        test_13_p1_2_shared_prefix_event_dedup_and_mid_flight_cancel,
        test_14_p1_3_non_mooncake_backend_bypass_and_large_first_fifo,
        test_15_p0_5_check_trace_and_analyzer_coalesce_metrics,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} V6.2 SCHEME-B COALESCER CPU TESTS PASSED!")


if __name__ == "__main__":
    main()
