#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Transactional Cross-Request PUT Queue Coalescer (v6.2.2 Scheme B).

Hardened against ALL external-review P0 & P1 counterexamples:
  - P0-1: 3-state tracking (`unchecked` / `live` / `cancelled`) + isolated per-entry
    cleanup so exceptions in `is_live_store_job` or continuous cleanup errors NEVER leak
    `stored_requests`, NEVER leave `unfinished_tasks > 0`, and ALWAYS release fences cleanly
    (publishing `_fatal_error` BEFORE releasing fences on unrecoverable cleanup failure).
  - P0-2: `PutStagingFatalSyncError` (including from `record_saved_offset` or `_disable()`
    drain failure) always publishes `_fatal_error` before fence release and re-raises.
  - P0-3: Works seamlessly with patched `_handle_request_exception()` so remaining queued
    cancelled requests never lose `completed_events`.
  - P1-1: `_drain_batch()` briefly acquires `th._request_submit_lock` while draining
    `get_nowait()`, preventing producer/consumer `1 + 15` splits; releases before any I/O.
  - P1-2: Re-checks `is_live_store_job` before `put()` and `_record_cpu_store_events()`,
    and deduplicates `BlockStored` events per physical key across shared-prefix requests.
  - P1-3: Mooncake-only backend guard + order-preserving contiguous small-request runs
    (large requests are never reordered behind later small requests).
  - P1-4: Emits `batch_id`, `ok_keys`, `failed_keys`, `error_stage` in `coalesce_r*.jsonl`.
"""

from __future__ import annotations

import json
import os
import queue
import time
from dataclasses import dataclass, field
from typing import Any

from vllm.logger import logger

try:
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_put_staging import (
        PutStagingFatalSyncError,
    )
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.runtime_config import (
        get_cfg_bool,
        get_cfg_int,
        get_cfg_str,
    )
except ImportError:
    from mooncake_put_staging import PutStagingFatalSyncError  # type: ignore[no-redef]
    from runtime_config import get_cfg_bool, get_cfg_int, get_cfg_str  # type: ignore[no-redef]

COALESCER_VERSION = "v6.2.2"


@dataclass
class _ItemEntry:
    """Tracks exact lifecycle of every item dequeued from `request_queue`."""

    idx: int
    kind: str  # "req" | "fence" | "sentinel"
    obj: Any
    track_state: str = "unchecked"  # "unchecked" | "live" | "cancelled"
    finished: bool = False
    acked: bool = False


@dataclass
class _PreparedSmallReq:
    entry: _ItemEntry
    req_meta: Any
    group_id: int
    token_len: int
    starts: list[int]
    ends: list[int]
    keys: list[str]
    block_ids_for_keys: list[int]
    block_ids_all: list[int]
    missing_starts: list[int] = field(default_factory=list)
    missing_ends: list[int] = field(default_factory=list)
    missing_keys: list[str] = field(default_factory=list)
    missing_block_ids: list[int] = field(default_factory=list)
    prepared_ranges: list[tuple[int, int]] = field(default_factory=list)
    prepared_keys: list[str] = field(default_factory=list)
    prepared_addrs: list[list[int]] = field(default_factory=list)
    prepared_sizes: list[list[int]] = field(default_factory=list)


class PutQueueCoalescer:
    """Transactional single-step cross-request coalescer for `KVCacheStoreSendingThread`."""

    def __init__(self, send_thread: Any) -> None:
        self._thread = send_thread
        self._trace_file: Any = None
        self._trace_broken = False
        self._batch_seq = 0
        self.stats: dict[str, int] = {
            "batches": 0,
            "reqs_drained": 0,
            "small_reqs": 0,
            "large_reqs": 0,
            "cancelled_reqs": 0,
            "empty_reqs": 0,
            "merged_exists_calls": 0,
            "merged_exists_keys": 0,
            "merged_put_waves": 0,
            "merged_put_keys": 0,
            "ok_keys": 0,
            "failed_keys": 0,
            "deduped_keys": 0,
            "unique_events_synced": 0,
            "fences_released": 0,
            "recoverable_errors": 0,
            "fatal_sync_errors": 0,
        }

    # --- Runtime config readers ---

    @staticmethod
    def is_enabled() -> bool:
        return get_cfg_bool("put_coalesce_enable", "MC6_PUT_COALESCE_ENABLE", False)

    @staticmethod
    def max_reqs() -> int:
        return max(1, get_cfg_int("put_coalesce_max_reqs", "MC6_PUT_COALESCE_MAX_REQS", 128))

    @staticmethod
    def small_req_max_blocks() -> int:
        return max(1, get_cfg_int("put_coalesce_small_max_blocks", "MC6_PUT_COALESCE_SMALL_MAX_BLOCKS", 4))

    @staticmethod
    def max_merged_blocks() -> int:
        return max(1, get_cfg_int("put_coalesce_max_blocks", "MC6_PUT_COALESCE_MAX_BLOCKS", 128))

    def _is_supported_backend(self) -> bool:
        m_store = getattr(self._thread, "m_store", None)
        if m_store is None:
            return False
        if hasattr(m_store, "_put_staging"):
            return True
        cls_name = type(m_store).__name__.lower()
        return ("mooncake" in cls_name) or ("fake" in cls_name) or ("mock" in cls_name)

    def _can_coalesce_thread(self) -> bool:
        th = self._thread
        if not self.is_enabled():
            return False
        if not self._is_supported_backend():
            return False
        if th.worker is not None and getattr(th.worker, "tp_mismatch", False):
            return False
        if getattr(th, "host_memory_group_ids", None):
            return False
        if getattr(th, "kv_role", "") == "kv_consumer":
            return False
        return True

    def _get_put_staging(self) -> Any:
        return getattr(self._thread.m_store, "_put_staging", None)

    def _publish_fatal(self, exc: BaseException) -> None:
        th = self._thread
        with th._request_submit_lock:
            if th._fatal_error is None:
                th._fatal_error = exc

    def _record_trace(self, rec: dict[str, Any]) -> None:
        if self._trace_broken:
            return
        tdir = os.getenv("MC6_TRACE_DIR")
        if not tdir:
            return
        try:
            if self._trace_file is None:
                os.makedirs(tdir, exist_ok=True)
                rank = getattr(self._thread, "tp_rank", 0)
                self._trace_file = open(
                    os.path.join(tdir, f"coalesce_r{rank}.jsonl"),
                    "a",
                    encoding="utf-8",
                    buffering=1,
                )
            self._trace_file.write(json.dumps(rec, separators=(",", ":")) + "\n")
        except Exception as exc:
            self._trace_broken = True
            logger.warning("PutQueueCoalescer trace disabled after I/O error: %s", exc)

    # --- Transactional helpers (isolated per-entry error containment) ---

    def _ack(self, entry: _ItemEntry) -> None:
        if not entry.acked:
            entry.acked = True
            self._thread.request_queue.task_done()

    def _emit_completed_event(self, req_meta: Any) -> None:
        eid = getattr(req_meta, "event_id", None)
        if eid is not None:
            th = self._thread
            with th.completed_events_lock:
                th.completed_events[eid] = th.completed_events.get(eid, 0) + 1

    def _finish_req(self, entry: _ItemEntry, *, succeeded: bool) -> BaseException | None:
        """Finalize one request entry safely; never raises unless fatal sync needs propagation.

        Returns any fatal/unrecoverable exception observed during cleanup so the caller can
        publish `_fatal_error` BEFORE releasing fences while still finishing all remaining entries.
        """
        if entry.finished:
            self._ack(entry)
            return None
        entry.finished = True
        req_meta = entry.obj
        th = self._thread
        fatal_seen: BaseException | None = None
        should_finish_store_job = (entry.track_state != "cancelled")
        try:
            if entry.track_state == "live":
                still_live = False
                try:
                    still_live = bool(th.is_live_store_job(req_meta))
                except PutStagingFatalSyncError as exc:
                    fatal_seen = exc
                    self._publish_fatal(exc)
                except Exception as exc:
                    fatal_seen = exc
                    logger.exception("Error re-checking liveness for request %s", req_meta.req_id)
                if still_live:
                    try:
                        if succeeded:
                            th.record_saved_offset(req_meta, req_meta.token_len_chunk)
                            th._clear_retry_token_ids(req_meta)
                        else:
                            th._remember_retry_token_ids(req_meta)
                    except PutStagingFatalSyncError as exc:
                        fatal_seen = exc
                        self._publish_fatal(exc)
                    except Exception:
                        logger.exception(
                            "Error finalizing saved offset for request %s; preserving job cleanup",
                            req_meta.req_id,
                        )
                        try:
                            th._remember_retry_token_ids(req_meta)
                        except Exception:
                            pass
            elif entry.track_state == "unchecked":
                # P0-1 FIX: Phase 0 failed before checking this entry. Remember retry if live
                # and still call finish_store_job(req_meta) (which checks store_job_id safely).
                try:
                    if th.is_live_store_job(req_meta):
                        th._remember_retry_token_ids(req_meta)
                except PutStagingFatalSyncError as exc:
                    fatal_seen = exc
                    self._publish_fatal(exc)
                except Exception:
                    pass
        finally:
            try:
                if should_finish_store_job:
                    remaining = th.finish_store_job(req_meta)
                    if remaining == 0:
                        th.set_finished_request(req_meta.req_id)
            except Exception as exc:
                if fatal_seen is None:
                    fatal_seen = exc
                logger.exception("Error in finish_store_job for request %s", req_meta.req_id)
            try:
                self._emit_completed_event(req_meta)
            except Exception as exc:
                if fatal_seen is None:
                    fatal_seen = exc
                logger.exception("Error emitting completed_event for request %s", req_meta.req_id)
            try:
                self._ack(entry)
            except Exception as exc:
                if fatal_seen is None:
                    fatal_seen = exc
                logger.exception("Error acknowledging request_queue for request %s", req_meta.req_id)
        return fatal_seen

    def _release_fence(self, entry: _ItemEntry) -> None:
        if not entry.finished:
            entry.finished = True
            entry.obj.done.set()
            self.stats["fences_released"] += 1
        self._ack(entry)

    def _fail_all_remaining(
        self, entries: list[_ItemEntry], *, fatal_exc: BaseException | None = None
    ) -> BaseException | None:
        first_fatal: BaseException | None = fatal_exc
        if first_fatal is not None:
            # Publish _fatal_error BEFORE releasing any fence so wait_for_previous_save()
            # immediately observes the fatal error instead of reusing source KV!
            self._publish_fatal(first_fatal)
        # Pass 1: Finish all requests and sentinels first.
        for entry in entries:
            if entry.kind == "req":
                err = self._finish_req(entry, succeeded=False)
                if err is not None:
                    if isinstance(err, PutStagingFatalSyncError) or first_fatal is None:
                        first_fatal = err
                        self._publish_fatal(err)
            elif entry.kind != "fence":
                self._ack(entry)
        # Pass 2: Publish any newly discovered fatal/cleanup error, then release all fences.
        if first_fatal is not None:
            self._publish_fatal(first_fatal)
        for entry in entries:
            if entry.kind == "fence":
                self._release_fence(entry)
        return first_fatal

    def _drain_batch(self, first_item: Any, fence_cls: type) -> tuple[list[_ItemEntry], bool]:
        th = self._thread
        entries: list[_ItemEntry] = [_ItemEntry(idx=0, kind="req", obj=first_item)]
        req_count = 1
        max_r = self.max_reqs()
        saw_sentinel = False

        # P1-1 FIX: Briefly hold _request_submit_lock while draining already-enqueued items
        # so add_save_batch() finishes publishing all ReqMetas + fence of the step before
        # we drain (eliminating 1 + 15 splits). Released immediately before any I/O.
        with th._request_submit_lock:
            while req_count < max_r:
                if th._stopping.is_set():
                    break
                try:
                    nxt = th.request_queue.get_nowait()
                except queue.Empty:
                    break
                idx = len(entries)
                if nxt is None:
                    entries.append(_ItemEntry(idx=idx, kind="sentinel", obj=None))
                    saw_sentinel = True
                    break
                if isinstance(nxt, fence_cls):
                    entries.append(_ItemEntry(idx=idx, kind="fence", obj=nxt))
                    # Stop at first fence so we never cross into a future vLLM step batch.
                    break
                entries.append(_ItemEntry(idx=idx, kind="req", obj=nxt))
                req_count += 1

        return entries, saw_sentinel

    def _extract_candidates(
        self, entry: _ItemEntry
    ) -> tuple[_PreparedSmallReq | None, bool]:
        """Extract candidate keys for one live ReqMeta (matches upstream kv_transfer.py verbatim).

        Returns `(prepared_or_None, is_large_or_special)`.
        If `(None, False)`, the request has 0 candidate keys (immediately succeeded).
        If `(None, True)`, route directly to unmodified single-request `_handle_stored_request`.
        """
        th = self._thread
        req_meta = entry.obj
        if getattr(req_meta, "can_save", True) is False:
            return None, True
        if getattr(req_meta, "boundary_puts", None):
            return None, True

        req_id = req_meta.req_id
        token_len = req_meta.token_len_chunk
        if token_len <= 0:
            return None, False

        raw_gids = getattr(req_meta, "kv_cache_group_ids", None) or [0]
        if hasattr(th.token_database, "project_group_ids"):
            group_ids = th.token_database.project_group_ids(raw_gids)
        else:
            group_ids = list(raw_gids)
        if not group_ids or len(group_ids) != 1:
            return None, True
        group_id = group_ids[0]

        if hasattr(th, "_get_block_size"):
            group_block_size = th._get_block_size(group_id)
        else:
            group_block_size = th.block_size
        block_ids = req_meta.block_ids_by_group[group_id]
        save_start_token = th.get_saved_offset(req_id)
        align_state_group = group_id < len(th.group_uses_align_state) and th.group_uses_align_state[group_id]
        if hasattr(th, "_skip_null_blocks"):
            skip_null_blocks = th._skip_null_blocks(req_meta, group_id)
        else:
            skip_null_blocks = not align_state_group

        store_masks = None
        if hasattr(th.token_database, "store_mask"):
            try:
                store_masks = th.token_database.store_mask(token_len, req_meta.num_prompt_tokens)
            except AssertionError:
                store_masks = None
        elif getattr(req_meta, "store_mask", None) is not None:
            store_masks = req_meta.store_mask
        group_store_mask = (
            store_masks[group_id] if store_masks is not None and group_id < len(store_masks) else None
        )
        if group_store_mask is not None and not group_store_mask:
            return None, False

        load_spec = getattr(req_meta, "load_spec", None)
        skip_start = load_spec.vllm_cached_tokens if load_spec is not None else 0
        skip_end = load_spec.store_skip_tokens if load_spec is not None else 0
        save_start = 0 if align_state_group else save_start_token

        def should_skip(start: int, end: int, cur_save_start: int) -> bool:
            if end <= cur_save_start:
                return True
            return skip_end > skip_start and start >= skip_start and end <= skip_end

        def chunk_filter(
            start: int,
            gbs: int = group_block_size,
            ss: int = save_start,
        ) -> bool:
            return not should_skip(start, start + gbs, ss)

        if group_id in th.sharded_mamba_group_ids:
            shard_rank, shard_size = 0, 1
        else:
            shard_rank, shard_size = th.block_write_sharding(group_id)

        starts: list[int] = []
        ends: list[int] = []
        keys: list[str] = []
        key_block_ids: list[int] = []

        iterator = th.token_database.process_token_key_strings_with_block_ids(
            token_len,
            req_meta.block_hashes,
            block_ids,
            kv_cache_group_id=group_id,
            skip_null_blocks=skip_null_blocks,
            chunk_filter=chunk_filter,
            shard_rank=shard_rank,
            shard_size=shard_size,
            chunk_mask=group_store_mask,
        )
        for start, end, key, _block_hash, block_id in iterator:
            if block_id <= 0:
                continue
            starts.append(start)
            ends.append(end)
            keys.append(key)
            key_block_ids.append(block_id)

        if not keys:
            return None, False
        if len(keys) > self.small_req_max_blocks():
            return None, True

        return (
            _PreparedSmallReq(
                entry=entry,
                req_meta=req_meta,
                group_id=group_id,
                token_len=token_len,
                starts=starts,
                ends=ends,
                keys=keys,
                block_ids_for_keys=key_block_ids,
                block_ids_all=block_ids,
            ),
            False,
        )

    def _compute_wave_size(self, merged_sizes: list[list[int]]) -> int:
        """Choose PUT wave size: 1 big wave for B1 (off), slot-sized waves for B2 (fast)."""
        pst = self._get_put_staging()
        if pst is None or pst.disabled or pst._current_mode() == "off":
            return max(1, self.max_merged_blocks())
        block_bytes = sum(merged_sizes[0]) if merged_sizes and merged_sizes[0] else 0
        cap_blocks = pst.max_blocks_for_block_bytes(block_bytes)
        if cap_blocks >= 2:
            return min(cap_blocks, self.max_merged_blocks())
        return max(1, self.max_merged_blocks())

    def _execute_small_run(
        self,
        small_reqs: list[_PreparedSmallReq],
        counters: dict[str, int],
        stage_ref: list[str],
    ) -> BaseException | None:
        """Execute one contiguous run of small requests via merged exists + deduplicated PUT waves."""
        if not small_reqs:
            return None
        th = self._thread
        fatal_seen: BaseException | None = None

        # 2a. Single merged deduplicated `exists()` across all small requests in this run.
        stage_ref[0] = "exists"
        unique_keys: list[str] = []
        seen_keys: set[str] = set()
        for sr in small_reqs:
            for k in sr.keys:
                if k not in seen_keys:
                    seen_keys.add(k)
                    unique_keys.append(k)

        counters["exists_keys"] += len(unique_keys)
        self.stats["merged_exists_calls"] += 1
        self.stats["merged_exists_keys"] += len(unique_keys)

        missing_indices = th._get_missing_indices(
            unique_keys,
            require_exists_check=th.enable_kv_event,
            req_id=small_reqs[0].req_meta.req_id,
        )
        if missing_indices is None:
            for sr in small_reqs:
                err = self._finish_req(sr.entry, succeeded=False)
                if isinstance(err, PutStagingFatalSyncError):
                    fatal_seen = err
            return fatal_seen

        missing_set = {unique_keys[i] for i in missing_indices}
        active_small: list[_PreparedSmallReq] = []
        for sr in small_reqs:
            for idx_k, k in enumerate(sr.keys):
                if k in missing_set:
                    sr.missing_starts.append(sr.starts[idx_k])
                    sr.missing_ends.append(sr.ends[idx_k])
                    sr.missing_keys.append(k)
                    sr.missing_block_ids.append(sr.block_ids_for_keys[idx_k])
            if not sr.missing_keys:
                err = self._finish_req(sr.entry, succeeded=True)
                if isinstance(err, PutStagingFatalSyncError):
                    return err
            else:
                active_small.append(sr)

        # 2b. Prepare local KV descriptors + deduplicated NPU event sync + mid-batch cancel re-check.
        stage_ref[0] = "prepare"
        ready_small: list[_PreparedSmallReq] = []
        synced_event_ids: set[int] = set()
        for sr in active_small:
            # P1-2 FIX: Skip requests cancelled while exists() was in flight.
            if not th.is_live_store_job(sr.req_meta):
                sr.entry.track_state = "cancelled"
                counters["cancelled"] += 1
                self.stats["cancelled_reqs"] += 1
                err = self._finish_req(sr.entry, succeeded=False)
                if isinstance(err, PutStagingFatalSyncError):
                    return err
                continue
            for idx_m, start in enumerate(sr.missing_starts):
                addr, size, _ = th._prepare_value(
                    start,
                    sr.missing_ends[idx_m],
                    sr.block_ids_all,
                    kv_cache_group_id=sr.group_id,
                    block_id=sr.missing_block_ids[idx_m],
                )
                if not addr or not size:
                    continue
                sr.prepared_ranges.append((start, sr.missing_ends[idx_m]))
                sr.prepared_keys.append(sr.missing_keys[idx_m])
                sr.prepared_addrs.append(addr)
                sr.prepared_sizes.append(size)
            if not sr.prepared_keys:
                err = self._finish_req(sr.entry, succeeded=True)
                if isinstance(err, PutStagingFatalSyncError):
                    return err
                continue
            stage_ref[0] = "event_sync"
            ev = getattr(sr.req_meta, "current_event", None)
            if ev is not None and id(ev) not in synced_event_ids:
                ev.synchronize()
                synced_event_ids.add(id(ev))
                counters["events_synced"] += 1
                self.stats["unique_events_synced"] += 1
            stage_ref[0] = "prepare"
            ready_small.append(sr)

        if not ready_small:
            return None

        # 2c. Deduplicate keys across live requests & submit merged PUT waves.
        stage_ref[0] = "put"
        merged_keys: list[str] = []
        merged_addrs: list[list[int]] = []
        merged_sizes: list[list[int]] = []
        merged_sessions: list[str] = []
        key_seen: set[str] = set()
        deduped = 0

        for sr in ready_small:
            aff = sr.req_meta.affinity_session_id
            for k, a, s in zip(sr.prepared_keys, sr.prepared_addrs, sr.prepared_sizes):
                if k in key_seen:
                    deduped += 1
                    continue
                key_seen.add(k)
                merged_keys.append(k)
                merged_addrs.append(a)
                merged_sizes.append(s)
                merged_sessions.append(aff)

        self.stats["deduped_keys"] += deduped
        counters["put_keys"] += len(merged_keys)
        self.stats["merged_put_keys"] += len(merged_keys)

        wave_sz = self._compute_wave_size(merged_sizes)
        key_ok: dict[str, bool] = {}

        for off in range(0, len(merged_keys), wave_sz):
            w_keys = merged_keys[off : off + wave_sz]
            w_addrs = merged_addrs[off : off + wave_sz]
            w_sizes = merged_sizes[off : off + wave_sz]
            w_sessions = merged_sessions[off : off + wave_sz]
            counters["put_waves"] += 1
            self.stats["merged_put_waves"] += 1
            put_result = th.m_store.put(w_keys, w_addrs, w_sizes, w_sessions)
            if isinstance(put_result, list):
                if len(put_result) != len(w_keys):
                    for k in w_keys:
                        key_ok[k] = False
                else:
                    for k, ok_flag in zip(w_keys, put_result):
                        key_ok[k] = bool(ok_flag)
            elif put_result is True:
                for k in w_keys:
                    key_ok[k] = True
            else:
                for k in w_keys:
                    key_ok[k] = False

        ok_cnt = sum(1 for v in key_ok.values() if v)
        fail_cnt = len(merged_keys) - ok_cnt
        counters["ok_keys"] += ok_cnt
        counters["failed_keys"] += fail_cnt
        self.stats["ok_keys"] += ok_cnt
        self.stats["failed_keys"] += fail_cnt

        # 2d. Per-request completion with deduplicated BlockStored events (P1-2 FIX).
        stage_ref[0] = "finalize"
        published_event_keys: set[str] = set()
        for sr in ready_small:
            still_live = th.is_live_store_job(sr.req_meta)
            succ_ranges_all = [
                rng
                for rng, k in zip(sr.prepared_ranges, sr.prepared_keys)
                if key_ok.get(k, False)
            ]
            if still_live and succ_ranges_all:
                # Publish BlockStored at most once per unique physical key in this batch.
                event_ranges = []
                for rng, k in zip(sr.prepared_ranges, sr.prepared_keys):
                    if key_ok.get(k, False) and k not in published_event_keys:
                        published_event_keys.add(k)
                        event_ranges.append(rng)
                if event_ranges:
                    th._record_cpu_store_events(sr.req_meta, sr.group_id, sr.token_len, event_ranges)
            all_ok = still_live and (len(succ_ranges_all) == len(sr.prepared_keys))
            err = self._finish_req(sr.entry, succeeded=all_ok)
            if isinstance(err, PutStagingFatalSyncError):
                return err
            if err is not None and fatal_seen is None:
                fatal_seen = err

        return fatal_seen

    # --- Main entry point ---

    def try_handle_request(self, first_item: Any, fence_cls: type) -> bool:
        """Handle `first_item` plus any queued peers transactionally.

        Returns:
            True: handled completely (caller returns immediately).
            False: bypassed before touching the queue (caller runs upstream `_handle_request`).
        """
        if isinstance(first_item, fence_cls) or first_item is None:
            return False
        if not self._can_coalesce_thread():
            return False

        th = self._thread
        t0 = time.perf_counter_ns()
        self._batch_seq += 1
        batch_id = self._batch_seq
        entries, saw_sentinel = self._drain_batch(first_item, fence_cls)

        req_entries = [e for e in entries if e.kind == "req"]
        fence_entries = [e for e in entries if e.kind == "fence"]
        self.stats["batches"] += 1
        self.stats["reqs_drained"] += len(req_entries)

        counters: dict[str, int] = {
            "small": 0,
            "large": 0,
            "cancelled": 0,
            "empty": 0,
            "exists_keys": 0,
            "put_keys": 0,
            "ok_keys": 0,
            "failed_keys": 0,
            "put_waves": 0,
            "events_synced": 0,
        }
        stage_ref = ["phase0_liveness"]
        error_stage = ""
        deferred_fatal: BaseException | None = None

        try:
            # Phase 0: Snapshot store_job liveness for EVERY dequeued request upfront.
            # Entries remain track_state="unchecked" if an exception aborts this loop early,
            # guaranteeing _fail_all_remaining still calls finish_store_job() on them (P0-1 FIX).
            for entry in req_entries:
                if th.is_live_store_job(entry.obj):
                    entry.track_state = "live"
                else:
                    entry.track_state = "cancelled"

            # Phase 1-3: Preserve queue ordering by flushing contiguous small-request runs
            # before executing any large/special request (P1-3 FIX).
            current_small_run: list[_PreparedSmallReq] = []
            for entry in req_entries:
                if entry.track_state == "cancelled":
                    counters["cancelled"] += 1
                    self.stats["cancelled_reqs"] += 1
                    err = self._finish_req(entry, succeeded=False)
                    if isinstance(err, PutStagingFatalSyncError):
                        raise err
                    continue

                stage_ref[0] = "extract"
                prep, is_large = self._extract_candidates(entry)
                if is_large:
                    if current_small_run:
                        err = self._execute_small_run(current_small_run, counters, stage_ref)
                        current_small_run.clear()
                        if isinstance(err, PutStagingFatalSyncError):
                            raise err
                        if err is not None and deferred_fatal is None:
                            deferred_fatal = err
                    counters["large"] += 1
                    self.stats["large_reqs"] += 1
                    stage_ref[0] = "large_put"
                    req_meta = entry.obj
                    try:
                        succeeded = bool(th._handle_stored_request(req_meta))
                    except PutStagingFatalSyncError:
                        raise
                    except Exception:
                        logger.exception("Failed large request %s inside coalesced batch", req_meta.req_id)
                        succeeded = False
                    err = self._finish_req(entry, succeeded=succeeded)
                    if isinstance(err, PutStagingFatalSyncError):
                        raise err
                    if err is not None and deferred_fatal is None:
                        deferred_fatal = err
                elif prep is None:
                    counters["empty"] += 1
                    self.stats["empty_reqs"] += 1
                    err = self._finish_req(entry, succeeded=True)
                    if isinstance(err, PutStagingFatalSyncError):
                        raise err
                    if err is not None and deferred_fatal is None:
                        deferred_fatal = err
                else:
                    counters["small"] += 1
                    self.stats["small_reqs"] += 1
                    current_small_run.append(prep)

            if current_small_run:
                err = self._execute_small_run(current_small_run, counters, stage_ref)
                current_small_run.clear()
                if isinstance(err, PutStagingFatalSyncError):
                    raise err
                if err is not None and deferred_fatal is None:
                    deferred_fatal = err

            if deferred_fatal is not None:
                self._publish_fatal(deferred_fatal)

            # Phase 4: Release fence(s) strictly AFTER all preceding requests completed.
            stage_ref[0] = "fence"
            for f_entry in fence_entries:
                self._release_fence(f_entry)
            for s_entry in entries:
                if s_entry.kind == "sentinel":
                    self._ack(s_entry)

        except PutStagingFatalSyncError as fatal_exc:
            error_stage = stage_ref[0]
            self.stats["fatal_sync_errors"] += 1
            self._fail_all_remaining(entries, fatal_exc=fatal_exc)
            raise
        except Exception as exc:
            error_stage = stage_ref[0]
            self.stats["recoverable_errors"] += 1
            logger.exception("Recoverable error inside PutQueueCoalescer at %s; failing remaining batch items cleanly", error_stage)
            cleanup_err = self._fail_all_remaining(entries, fatal_exc=None)
            if isinstance(cleanup_err, PutStagingFatalSyncError):
                raise cleanup_err from exc
        finally:
            # Hard safety net: guarantee every dequeued item is finished & task_done()'d once.
            # Publish any fatal error BEFORE releasing remaining fences.
            unhandled_err: BaseException | None = None
            for entry in entries:
                if not entry.finished and entry.kind == "req":
                    err = self._finish_req(entry, succeeded=False)
                    if err is not None and unhandled_err is None:
                        unhandled_err = err
                elif not entry.finished and entry.kind != "fence":
                    self._ack(entry)
                elif not entry.acked and entry.kind != "fence":
                    self._ack(entry)
            if unhandled_err is not None:
                self._publish_fatal(unhandled_err)
            for entry in entries:
                if entry.kind == "fence":
                    self._release_fence(entry)

            t1 = time.perf_counter_ns()
            self._record_trace({
                "event": "coalesce_batch",
                "version": COALESCER_VERSION,
                "batch_id": batch_id,
                "tag": get_cfg_str("trace_tag", "MC6_TRACE_TAG", ""),
                "rank": getattr(th, "tp_rank", 0),
                "n_reqs": len(req_entries),
                "n_small": counters["small"],
                "n_large": counters["large"],
                "n_cancelled": counters["cancelled"],
                "n_empty": counters["empty"],
                "exists_keys": counters["exists_keys"],
                "put_keys": counters["put_keys"],
                "ok_keys": counters["ok_keys"],
                "failed_keys": counters["failed_keys"],
                "put_waves": counters["put_waves"],
                "events_synced": counters["events_synced"],
                "fences": len(fence_entries),
                "error_stage": error_stage,
                "total_ms": (t1 - t0) / 1e6,
            })

            if saw_sentinel:
                th._stopping.set()

        return True
