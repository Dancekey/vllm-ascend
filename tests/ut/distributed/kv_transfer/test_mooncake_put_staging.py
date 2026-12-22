#!/usr/bin/env python3
"""Comprehensive pure-CPU regression suite for Mooncake STORE (PUT-Only) v6.1.1 Scheme A.

Covers ALL 1st-round & 2nd-round review items (14 tests, including real patched overlay execution):
 1. P0-8: Zero mooncake import when default OFF + strict bool parsing
 2. P0-8 & P0-4: Worker/Backend config parity matrix + shared global_te disabled
 3. P0-1 & P1-1: Real 4-arg batch_memcpy_kernel + grid=(708,) + alternating 2->4->2->2 + general fallback
 4. P1-9: Arbitrary-precision int64 overflow rejection
 5. P0-5: Stream init failure registration rollback + clean suspend order
 6. P0-6 & P0-7: Conservative negative codes (-200/-705/-800/-901) + stream sync failure
 7. P2-4: Analyzer per-rank grouping, failure separation, and wait_save summary
 8. P0-1: AST signature parity against real fe2b18be30d5 ops/triton/batch_memcpy.py
 9. 2nd-round Blocking #2: Real patched Backend release_for_recovery aborts store.close() on
    unregister failure + weakref proves quarantined scratch survives Backend/Staging GC!
10. 2nd-round Blocking #1: Real patched Backend.put() propagates PutStagingFatalSyncError
    and unregister_kv_caches() refuses to unregister source KV!
11. 2nd-round Blocking #3: Concurrent PUT vs unregister_kv_caches() NEVER interleaves native PUT!
12. 2nd-round Blocking #4 & #5: Real patched True-OFF dynamic trace_tag captured by analyzer
    + trace OSError NEVER alters PUT return value or wait_for_previous_save() fence clearing!
13. 2nd-round Blocking #8: sleep/wake verifier rejects missing trace & failed staged PUTs!
14. 2nd-round Blocking #10: Analyzer checks exact rank SET ({0,99} rejected) and matched per-block denominators!
"""

from __future__ import annotations

import ast
import contextlib
import ctypes
import gc
import hashlib
import json
import logging
import os
import sys
import tempfile
import threading
import time
import types
import unittest
import weakref
from pathlib import Path
from unittest import mock

import numpy as np
import torch

KIT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT_DIR))

if "vllm" not in sys.modules:
    vllm_mod = types.ModuleType("vllm")
    logger_mod = types.ModuleType("vllm.logger")
    logger_mod.logger = logging.getLogger("vllm_test")
    vllm_mod.logger = logger_mod
    sys.modules["vllm"] = vllm_mod
    sys.modules["vllm.logger"] = logger_mod

import mooncake_put_staging as mps
import runtime_config as rc
from v6_analyze import analyze_v6
from v6_bench_client import evaluate_sleep_wake_trace


def _find_upstream_root() -> Path | None:
    for p in (
        Path("/rt/ascend/vllm_ascend"),
        Path(r"D:\KS-experiment-archives\KS-PP2-MAIN-1219\src\vllm_ascend"),
    ):
        if (p / "distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py").exists():
            return p
    return None


def _build_patched_file_in_temp(rel_path: str, tmp_dir: Path) -> Path:
    """Apply real setup_overlay_v6.py patches to a copy of upstream fe2b18be30d5 file."""
    up = _find_upstream_root()
    assert up is not None, "Upstream vllm_ascend tree not found"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    import setup_overlay_v6 as sov

    rel_mb = Path("distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py")
    rel_kt = Path("distributed/kv_transfer/kv_pool/ascend_store/kv_transfer.py")
    rel_pw = Path("distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py")
    rel_wk = Path("worker/worker.py")
    for rel in (rel_mb, rel_kt, rel_pw, rel_wk):
        target = tmp_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text((up / rel).read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_dir / "distributed/kv_transfer/kv_pool/ascend_store/backend").mkdir(parents=True, exist_ok=True)

    with (
        mock.patch.object(sov, "SRC", up),
        mock.patch.object(sov, "DST", tmp_dir),
        mock.patch.object(sov, "clone_tree_with_copy_targets", lambda *a, **kw: None),
    ):
        sov.main()
    return tmp_dir / rel_path


def _extract_class_methods(py_path: Path, class_name: str, method_names: list[str], extra_ns: dict) -> dict:
    """Extract & compile real patched methods from an overlay file for hermetic CPU execution."""
    src = py_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    ns = dict(extra_ns)
    out = {}
    for item in cls_node.body:
        if isinstance(item, ast.FunctionDef) and item.name in method_names:
            mod = ast.Module(body=[item], type_ignores=[])
            ast.fix_missing_locations(mod)
            exec(compile(mod, str(py_path), "exec"), ns)
            out[item.name] = ns[item.name]
    return out


class _FakeStream:
    def __init__(self, device=None, fail_sync: bool = False):
        self.device = device
        self.fail_sync = fail_sync
        self.sync_calls = 0

    def synchronize(self):
        self.sync_calls += 1
        if self.fail_sync:
            raise RuntimeError("injected stream synchronize failure")


class _FakeNpuModule:
    def __init__(self, fail_stream_init: bool = False, fail_sync: bool = False):
        self.fail_stream_init = fail_stream_init
        self.fail_sync = fail_sync
        self.last_stream: _FakeStream | None = None

    def current_device(self) -> int:
        return 0

    def Stream(self, device=None):
        if self.fail_stream_init:
            raise RuntimeError("injected Stream init failure")
        self.last_stream = _FakeStream(device=device, fail_sync=self.fail_sync)
        return self.last_stream

    @contextlib.contextmanager
    def stream(self, _stream):
        yield


class _ExactUpstreamKernelMock:
    """Enforces exact fe2b18be30d5 batch_memcpy_kernel signature & grid=(n,) byte copy."""

    def __init__(self) -> None:
        self.launches: list[tuple[tuple[int, ...], int]] = []

    def __getitem__(self, grid: tuple[int, ...]):
        assert isinstance(grid, tuple) and len(grid) == 1, f"Expected 1D grid (n,), got {grid}"

        def _launch(src_ptrs, dst_ptrs, sizes, *, BLOCK_SIZE: int):
            assert BLOCK_SIZE == 8192, f"Expected BLOCK_SIZE=8192, got {BLOCK_SIZE}"
            n_prog = int(grid[0])
            self.launches.append((grid, BLOCK_SIZE))
            s_arr = src_ptrs.numpy()
            d_arr = dst_ptrs.numpy()
            sz_arr = sizes.numpy()
            for pid in range(n_prog):
                ctypes.memmove(int(d_arr[pid]), int(s_arr[pid]), int(sz_arr[pid]))

        return _launch


class _FakeMooncakeStore:
    def __init__(self, return_code: int | list[int] = 0, unreg_rc: int = 0, put_delay_s: float = 0.0):
        self.return_code = return_code
        self.unreg_rc = unreg_rc
        self.put_delay_s = put_delay_s
        self.saved: dict[str, bytes] = {}
        self.calls: list[tuple[list[str], list[list[int]], list[list[int]]]] = []
        self.events: list[str] = []
        self.put_started = threading.Event()
        self.allow_put_finish = threading.Event()
        self.allow_put_finish.set()

    def register_buffer(self, ptr: int, size: int) -> int:
        self.events.append(f"register:{ptr}:{size}")
        return 0

    def unregister_buffer(self, ptr: int) -> int:
        self.events.append(f"unregister:{ptr}:{self.unreg_rc}")
        return self.unreg_rc

    def close(self) -> int:
        self.events.append("store_close")
        return 0

    def batch_put_from_multi_buffers(self, keys, targets, lengths, config):
        self.events.append(f"sdk_put_start:{len(keys)}:{len(targets[0])}")
        self.put_started.set()
        self.allow_put_finish.wait(timeout=5.0)
        if self.put_delay_s > 0:
            time.sleep(self.put_delay_s)
        self.calls.append((list(keys), [list(x) for x in targets], [list(x) for x in lengths]))
        for k, ts, ls in zip(keys, targets, lengths):
            chunks = []
            for addr, sz in zip(ts, ls):
                buf = (ctypes.c_ubyte * sz).from_address(int(addr))
                chunks.append(bytes(buf))
            self.saved[k] = b"".join(chunks)
        self.events.append(f"sdk_put_end:{len(keys)}")
        if isinstance(self.return_code, list):
            return list(self.return_code)
        return [self.return_code for _ in keys]


def _make_cpu_torch_empty_patch():
    orig_empty = torch.empty

    def _cpu_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        if "device" in kwargs and str(kwargs["device"]).startswith("npu"):
            kwargs["device"] = "cpu"
        return orig_empty(*args, **kwargs)

    return _cpu_empty


class TestMooncakePutV611SchemeA(unittest.TestCase):
    def setUp(self) -> None:
        rc.reset_runtime_cfg_cache()
        self._saved_env = dict(os.environ)
        for k in list(os.environ):
            if k.startswith(("MC6_", "ASCEND_", "MOONCAKE_")):
                os.environ.pop(k, None)

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._saved_env)
        rc.reset_runtime_cfg_cache()

    def test_01_zero_mooncake_import_and_strict_bool_when_off(self) -> None:
        with mock.patch.dict(sys.modules, {"mooncake": None, "mooncake.store": None}):
            for val in (None, False, 0, "false", "False", "0", "off", "no", ""):
                kv_cfg = types.SimpleNamespace(
                    kv_connector="AscendStoreConnector",
                    kv_role="kv_both",
                    kv_connector_extra_config={"backend": "mooncake", "mooncake_put_staging_enable": val},
                )
                self.assertEqual(mps.mooncake_put_staging_device_bytes(kv_cfg), 0, f"failed for {val!r}")

    def test_02_config_matrix_worker_backend_parity_and_p04_transport(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            central_json = Path(td) / "central.json"
            central_json.write_text(
                json.dumps({"global_segment_size": 0, "prefer_alloc_in_same_node": False, "protocol": "ascend"}),
                encoding="utf-8",
            )
            local16_json = Path(td) / "local16.json"
            local16_json.write_text(
                json.dumps({"global_segment_size": "4GB", "prefer_alloc_in_same_node": True, "protocol": "ascend"}),
                encoding="utf-8",
            )
            ssd_json = Path(td) / "ssd.json"
            ssd_json.write_text(
                json.dumps({"global_segment_size": 0, "enable_ssd_offload": True, "protocol": "ascend"}),
                encoding="utf-8",
            )

            expected_48m = (48 + 3) << 20
            os.environ["MOONCAKE_CONFIG_PATH"] = str(central_json)

            kv_base = {
                "kv_connector": "AscendStoreConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {"mooncake_put_staging_enable": True},
            }
            self.assertEqual(mps.mooncake_put_staging_device_bytes(kv_base), 0)
            self.assertEqual(
                mps.resolve_put_staging_decision(kv_base["kv_connector_extra_config"]).reason,
                "shared_global_te_unsupported",
            )

            os.environ["ASCEND_GLOBAL_RESOURCE_CONFIG"] = '{"store":{"comm_resource_config":{"qos":0}}}'
            self.assertEqual(mps.mooncake_put_staging_device_bytes(kv_base), expected_48m)
            dec = mps.resolve_put_staging_decision(kv_base["kv_connector_extra_config"])
            self.assertTrue(dec.enabled and dec.use_store_independent_te and dec.capacity_bytes == (48 << 20))

            kv_cons = {
                "kv_connector": "AscendStoreConnector",
                "kv_role": "kv_consumer",
                "kv_connector_extra_config": {"backend": "mooncake", "mooncake_put_staging_enable": True},
            }
            self.assertEqual(mps.mooncake_put_staging_device_bytes(kv_cons), 0)
            self.assertFalse(
                mps.resolve_put_staging_decision(
                    {**kv_cons["kv_connector_extra_config"], "_ascend_store_can_put": False}
                ).enabled
            )

            os.environ["MOONCAKE_CONFIG_PATH"] = str(local16_json)
            self.assertEqual(mps.mooncake_put_staging_device_bytes(kv_base), 0)
            os.environ["MOONCAKE_CONFIG_PATH"] = str(ssd_json)
            self.assertEqual(mps.mooncake_put_staging_device_bytes(kv_base), 0)

    def test_03_exact_kernel_signature_full_708_segments_and_alternating_templates(self) -> None:
        kernel_mock = _ExactUpstreamKernelMock()
        fake_npu = _FakeNpuModule()
        store = _FakeMooncakeStore(return_code=0)

        seg_sizes = [64 + (j % 5) * 8 for j in range(177)]
        block_bytes = sum(seg_sizes)
        num_blocks = 12
        total_bytes = num_blocks * block_bytes
        kv_buf = torch.arange(total_bytes, dtype=torch.int64).remainder(251).to(torch.uint8)
        base = int(kv_buf.data_ptr())
        layer_offs = []
        cur = 0
        for sz in seg_sizes:
            layer_offs.append(cur)
            cur += num_blocks * sz

        def make_req(bids: list[int]):
            addrs = [[base + layer_offs[j] + b * seg_sizes[j] for j in range(len(seg_sizes))] for b in bids]
            sizes = [list(seg_sizes) for _ in bids]
            return addrs, sizes

        def expected_block_bytes(b: int) -> bytes:
            raw = kv_buf.numpy()
            return b"".join(
                raw[layer_offs[j] + b * seg_sizes[j] : layer_offs[j] + (b + 1) * seg_sizes[j]].tobytes()
                for j in range(len(seg_sizes))
            )

        with (
            mock.patch.object(torch, "npu", fake_npu, create=True),
            mock.patch.object(torch, "empty", side_effect=_make_cpu_torch_empty_patch()),
            mock.patch.object(mps, "_get_batch_memcpy_kernel", return_value=kernel_mock),
        ):
            st = mps.MooncakePutStaging(
                capacity=4 * block_bytes + 1024,
                device=0,
                register_scratch_fn=store.register_buffer,
                unregister_scratch_fn=store.unregister_buffer,
            )
            st.register([base], [total_bytes])
            self.assertEqual(kernel_mock.launches[0], ((1,), 8192))

            for name, bids in [("k2a", [0, 1]), ("k4", [2, 3, 4, 5]), ("k2b", [6, 7]), ("k2c", [8, 9])]:
                keys = [f"{name}:b{b}" for b in bids]
                addrs, sizes = make_req(bids)
                res = st.transfer_put(store, keys, addrs, sizes, None)
                self.assertEqual(res, [0] * len(bids))
                self.assertEqual(kernel_mock.launches[-1], ((len(bids) * 177,), 8192))
                for k, b in zip(keys, bids):
                    self.assertEqual(
                        hashlib.sha256(store.saved[k]).hexdigest(),
                        hashlib.sha256(expected_block_bytes(b)).hexdigest(),
                    )

            a5, s5 = make_req([0, 1, 2, 3, 4])
            self.assertIsNone(st.transfer_put(store, [f"k5:b{i}" for i in range(5)], a5, s5, None))
            self.assertFalse(st.disabled)

    def test_04_int64_overflow_rejected(self) -> None:
        st = mps.MooncakePutStaging(capacity=64 << 20, device=0)
        st._regions = (np.asarray([4096], dtype=np.int64), np.asarray([1 << 40], dtype=np.int64))
        evil_sizes = [(1 << 63) - 8, (1 << 63) - 8] + [32] * 62
        addrs = [[4096 + j * 32 for j in range(64)], [8192 + j * 32 for j in range(64)]]
        self.assertIsNone(st._plan_fast(["a", "b"], addrs, [evil_sizes, evil_sizes]))
        self.assertIsNone(st._plan_general(["a", "b"], addrs, [evil_sizes, evil_sizes]))

    def test_05_prepare_stream_failure_rolls_back_registration(self) -> None:
        kernel_mock = _ExactUpstreamKernelMock()
        store = _FakeMooncakeStore()
        bad_npu = _FakeNpuModule(fail_stream_init=True)
        with (
            mock.patch.object(torch, "npu", bad_npu, create=True),
            mock.patch.object(torch, "empty", side_effect=_make_cpu_torch_empty_patch()),
            mock.patch.object(mps, "_get_batch_memcpy_kernel", return_value=kernel_mock),
        ):
            st = mps.MooncakePutStaging(
                capacity=65536,
                device=0,
                register_scratch_fn=store.register_buffer,
                unregister_scratch_fn=store.unregister_buffer,
            )
            st.register([4096], [65536])
            self.assertTrue(st.disabled)
            self.assertIsNone(st._scratch)
            self.assertEqual([e.split(":")[0] for e in store.events], ["register", "unregister"])

    def test_06_conservative_negative_codes_quarantine_scratch(self) -> None:
        kernel_mock = _ExactUpstreamKernelMock()
        seg_sizes = [64] * 64
        block_bytes = sum(seg_sizes)
        kv_buf = torch.zeros(4 * block_bytes, dtype=torch.uint8)
        base = int(kv_buf.data_ptr())
        addrs = [[base + (b * 64 + j) * 64 for j in range(64)] for b in range(2)]
        sizes = [list(seg_sizes) for _ in range(2)]

        for neg_code in (-200, -705, -800, -901):
            store = _FakeMooncakeStore(return_code=[0, neg_code])
            fake_npu = _FakeNpuModule()
            with (
                mock.patch.object(torch, "npu", fake_npu, create=True),
                mock.patch.object(torch, "empty", side_effect=_make_cpu_torch_empty_patch()),
                mock.patch.object(mps, "_get_batch_memcpy_kernel", return_value=kernel_mock),
            ):
                st = mps.MooncakePutStaging(
                    capacity=4 * block_bytes + 65536,
                    device=0,
                    register_scratch_fn=store.register_buffer,
                    unregister_scratch_fn=store.unregister_buffer,
                )
                st.register([base], [4 * block_bytes])
                scratch_ref = weakref.ref(st._scratch)
                res = st.transfer_put(store, ["k0", "k1"], addrs, sizes, None)
                self.assertEqual(res, [0, neg_code])
                self.assertTrue(st.disabled and st.scratch_unsafe)
                with self.assertRaises(RuntimeError):
                    st.suspend(unregister=True)
                # Destroy staging object -> weakref MUST STAY ALIVE via _QUARANTINED_BUFFERS!
                del st
                gc.collect()
                self.assertIsNotNone(scratch_ref(), f"Quarantined scratch was GC'd after {neg_code}!")

    def test_07_analyzer_wait_save_and_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            for r in range(2):
                (tdir / f"put_b_r{r}.jsonl").write_text(
                    json.dumps({"event": "backend_put", "tag": "warm_x", "rank": r, "keys": 2, "ok_keys": 2, "staged": True, "total_ms": 99.0, "ok": True}) + "\n"
                    + json.dumps({"event": "backend_put", "tag": "score_t1", "rank": r, "keys": 4, "ok_keys": 4, "staged": True, "total_ms": 2.0 + r, "ok": True}) + "\n",
                    encoding="utf-8",
                )
                (tdir / f"wait_save_r{r}.jsonl").write_text(
                    json.dumps({"event": "wait_prev_save", "tag": "score_t1", "rank": r, "step_seq": 1, "has_prev": False, "wait_ms": 0.0}) + "\n"
                    + json.dumps({"event": "wait_prev_save", "tag": "score_t1", "rank": r, "step_seq": 2, "has_prev": True, "wait_ms": 3.0 + r}) + "\n",
                    encoding="utf-8",
                )
            out = analyze_v6(tdir, expected_ranks=2)
            m = out["scored_put_metrics"]["score_t1"]
            self.assertTrue(m["rank_complete"])
            self.assertEqual(m["wait_prev_save"]["total_steps"], 4)
            self.assertEqual(m["wait_prev_save"]["waited_steps"], 2)
            self.assertEqual(m["wait_prev_save"]["wait_step_pct"], 50.0)

    def test_08_upstream_batch_memcpy_ast_signature_parity(self) -> None:
        up = _find_upstream_root()
        if up is None:
            self.skipTest("Upstream vllm_ascend not present")
        bm = up / "ops/triton/batch_memcpy.py"
        tree = ast.parse(bm.read_text(encoding="utf-8"))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "batch_memcpy_kernel")
        self.assertEqual([a.arg for a in fn.args.args], ["src_ptrs", "dst_ptrs", "sizes", "BLOCK_SIZE"])

    def _make_patched_backend_harness(self, tmp_dir: Path, store: _FakeMooncakeStore, staging: mps.MooncakePutStaging | None):
        mb_path = _build_patched_file_in_temp(
            "distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py", tmp_dir
        )
        ns = {
            "Any": object,
            "MemoryLocation": types.SimpleNamespace(HOST="HOST", DEVICE="DEVICE"),
            "PutStagingFatalSyncError": mps.PutStagingFatalSyncError,
            "_mc6_get_cfg_str": rc.get_cfg_str,
            "_emit_whole_key_debug_event": lambda *a, **kw: None,
            "json": json,
            "logger": logging.getLogger("test_mb"),
            "os": os,
            "threading": threading,
            "time": time,
        }
        methods = _extract_class_methods(
            mb_path,
            "MooncakeBackend",
            [
                "_get_put_lifecycle_cond",
                "_enter_put_lifecycle_block",
                "_exit_put_lifecycle_block",
                "release_for_recovery",
                "unregister_kv_caches",
                "restore_kv_caches",
                "put",
            ],
            ns,
        )
        cls = type("PatchedBackend", (), methods)
        obj = cls()
        obj.store = store
        obj.device_id = 0
        obj._store_init_lock = threading.Lock()
        obj._put_lifecycle_cond = threading.Condition()
        obj._active_puts = 0
        obj._put_lifecycle_blocked = False
        obj._device_regions = {4096: 65536}
        obj._released_regions = set()
        obj._lazy_init = False
        obj._store_initialized = True
        obj._put_staging = staging
        obj._put_btrace_file = None
        obj._put_btrace_broken = False
        obj.ensure_initialized = lambda: None
        obj._build_replicate_config = lambda: None
        return obj

    def test_09_real_overlay_unregister_failure_blocks_store_close(self) -> None:
        """2nd-round Blocking #2: Real patched release_for_recovery MUST NOT call store.close() when unregister fails."""
        if _find_upstream_root() is None:
            self.skipTest("Upstream vllm_ascend not present")
        kernel_mock = _ExactUpstreamKernelMock()
        store = _FakeMooncakeStore(unreg_rc=-500)
        fake_npu = _FakeNpuModule()
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(torch, "npu", fake_npu, create=True),
            mock.patch.object(torch, "empty", side_effect=_make_cpu_torch_empty_patch()),
            mock.patch.object(mps, "_get_batch_memcpy_kernel", return_value=kernel_mock),
        ):
            st = mps.MooncakePutStaging(
                capacity=65536,
                device=0,
                register_scratch_fn=store.register_buffer,
                unregister_scratch_fn=store.unregister_buffer,
            )
            st.register([4096], [65536])
            backend = self._make_patched_backend_harness(Path(td), store, st)
            with self.assertRaises(RuntimeError):
                backend.release_for_recovery()
            self.assertNotIn("store_close", store.events)
            self.assertIsNotNone(backend.store)
            self.assertTrue(st.scratch_unsafe)

    def test_10_real_overlay_sync_failure_propagates_and_blocks_kv_unregister(self) -> None:
        """2nd-round Blocking #1: Real patched Backend.put() re-raises PutStagingFatalSyncError & blocks KV unregister."""
        if _find_upstream_root() is None:
            self.skipTest("Upstream vllm_ascend not present")
        kernel_mock = _ExactUpstreamKernelMock()
        seg_sizes = [64] * 64
        block_bytes = sum(seg_sizes)
        kv_buf = torch.zeros(4 * block_bytes, dtype=torch.uint8)
        base = int(kv_buf.data_ptr())
        addrs = [[base + (b * 64 + j) * 64 for j in range(64)] for b in range(2)]
        sizes = [list(seg_sizes) for _ in range(2)]
        store = _FakeMooncakeStore(return_code=0)
        fake_npu = _FakeNpuModule(fail_sync=False)
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(torch, "npu", fake_npu, create=True),
            mock.patch.object(torch, "empty", side_effect=_make_cpu_torch_empty_patch()),
            mock.patch.object(mps, "_get_batch_memcpy_kernel", return_value=kernel_mock),
        ):
            st = mps.MooncakePutStaging(
                capacity=4 * block_bytes + 65536,
                device=0,
                register_scratch_fn=store.register_buffer,
                unregister_scratch_fn=store.unregister_buffer,
            )
            st.register([base], [4 * block_bytes])
            backend = self._make_patched_backend_harness(Path(td), store, st)
            backend._device_regions = {base: 4 * block_bytes}
            assert fake_npu.last_stream is not None
            fake_npu.last_stream.fail_sync = True

            # put() MUST raise PutStagingFatalSyncError (NOT return False, NOT call SDK!)
            with self.assertRaises(mps.PutStagingFatalSyncError):
                backend.put(["k0", "k1"], addrs, sizes)
            self.assertEqual(len(store.calls), 0)
            self.assertTrue(st.source_kv_unsafe)

            # Subsequent unregister_kv_caches() MUST refuse to unregister source KV!
            with self.assertRaises(mps.PutStagingFatalSyncError):
                backend.unregister_kv_caches()
            self.assertEqual(len(backend._released_regions), 0)
            self.assertFalse(any(e.startswith(f"unregister:{base}:") for e in store.events))

    def test_11_real_overlay_concurrent_put_vs_unregister_never_interleaves(self) -> None:
        """2nd-round Blocking #3: Concurrent PUT cannot bypass into native PUT while unregister_kv_caches runs."""
        if _find_upstream_root() is None:
            self.skipTest("Upstream vllm_ascend not present")
        kernel_mock = _ExactUpstreamKernelMock()
        seg_sizes = [64] * 64
        block_bytes = sum(seg_sizes)
        kv_buf = torch.zeros(4 * block_bytes, dtype=torch.uint8)
        base = int(kv_buf.data_ptr())
        addrs = [[base + (b * 64 + j) * 64 for j in range(64)] for b in range(2)]
        sizes = [list(seg_sizes) for _ in range(2)]
        store = _FakeMooncakeStore(return_code=0)
        store.allow_put_finish.clear()
        fake_npu = _FakeNpuModule()

        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(torch, "npu", fake_npu, create=True),
            mock.patch.object(torch, "empty", side_effect=_make_cpu_torch_empty_patch()),
            mock.patch.object(mps, "_get_batch_memcpy_kernel", return_value=kernel_mock),
        ):
            st = mps.MooncakePutStaging(
                capacity=4 * block_bytes + 65536,
                device=0,
                register_scratch_fn=store.register_buffer,
                unregister_scratch_fn=store.unregister_buffer,
            )
            st.register([base], [4 * block_bytes])
            backend = self._make_patched_backend_harness(Path(td), store, st)
            backend._device_regions = {base: 4 * block_bytes}

            put1_res: list = []
            t_put1 = threading.Thread(target=lambda: put1_res.append(backend.put(["a0", "a1"], addrs, sizes)))
            t_put1.start()
            self.assertTrue(store.put_started.wait(timeout=3.0))

            # Start unregister_kv_caches while put1 is in-flight -> MUST wait for put1!
            t_unreg = threading.Thread(target=backend.unregister_kv_caches)
            t_unreg.start()
            time.sleep(0.05)
            # While unregister is blocked waiting for put1, a NEW concurrent put2 MUST be rejected WITHOUT calling SDK!
            put2_res = backend.put(["b0", "b1"], addrs, sizes)
            self.assertFalse(put2_res)
            self.assertEqual(len(store.calls), 0)  # put2 did NOT sneak into native SDK!

            # Let put1 finish -> unregister now proceeds cleanly AFTER sdk_put_end!
            store.allow_put_finish.set()
            t_put1.join(timeout=3.0)
            t_unreg.join(timeout=3.0)
            self.assertEqual(put1_res, [[True, True]])
            idx_end = store.events.index("sdk_put_end:2")
            idx_unreg_src = next(i for i, e in enumerate(store.events) if e.startswith(f"unregister:{base}:"))
            self.assertLess(idx_end, idx_unreg_src)

    def test_12_real_overlay_true_off_dynamic_tag_and_trace_io_isolation(self) -> None:
        """2nd-round Blocking #4 & #5: True-OFF captures dynamic tag + trace OSError never flips PUT or fence."""
        if _find_upstream_root() is None:
            self.skipTest("Upstream vllm_ascend not present")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            tdir = tdp / "traces"
            cfg_file = tdp / "runtime_cfg.json"
            cfg_file.write_text(json.dumps({"trace_tag": "score_tier1_write_4k_P0_true_off"}), encoding="utf-8")
            os.environ["MC6_RUNTIME_CFG_FILE"] = str(cfg_file)
            os.environ["MC6_TRACE_DIR"] = str(tdir)
            rc.reset_runtime_cfg_cache()

            kv_buf = torch.zeros(256, dtype=torch.uint8)
            base = int(kv_buf.data_ptr())
            store = _FakeMooncakeStore(return_code=0)
            # True-OFF: staging is None!
            backend = self._make_patched_backend_harness(tdp / "ov", store, staging=None)
            self.assertEqual(backend.put(["k0", "k1"], [[base], [base + 64]], [[64], [64]]), [True, True])
            self.assertEqual(backend.put(["k2", "k3"], [[base], [base + 64]], [[64], [64]]), [True, True])

            # Test real patched pool_worker.wait_for_previous_save (both zero-wait & waited)
            pw_path = tdp / "ov/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py"
            pw_methods = _extract_class_methods(
                pw_path,
                "BaseKVPoolWorker",
                ["_mc6_write_wait_trace", "wait_for_previous_save"],
                {
                    "SAVE_BATCH_FAILURE_POLL_INTERVAL_S": 0.01,
                    "json": json,
                    "logger": logging.getLogger("test_pw"),
                    "os": os,
                    "time": time,
                },
            )
            pw = type("PatchedPW", (), pw_methods)()
            pw.tp_rank = 0
            pw._previous_save_batch = None
            pw.kv_send_thread = types.SimpleNamespace(raise_if_failed=lambda: None)
            try:
                with mock.patch.dict(
                    sys.modules,
                    {"vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.runtime_config": rc},
                ):
                    pw.wait_for_previous_save()  # has_prev=False
                    done_evt = threading.Event()
                    done_evt.set()
                    pw._previous_save_batch = types.SimpleNamespace(done=done_evt)
                    pw.wait_for_previous_save()  # has_prev=True
                    self.assertIsNone(pw._previous_save_batch)

                out = analyze_v6(tdir, expected_ranks=1)
                m = out["scored_put_metrics"]["score_tier1_write_4k_P0_true_off"]
                self.assertEqual(m["n_calls"], 2)
                self.assertEqual(m["ok_calls"], 2)
                self.assertEqual(m["succeeded_blocks"], 4)
                self.assertEqual(m["wait_prev_save"]["total_steps"], 2)
                self.assertEqual(m["wait_prev_save"]["waited_steps"], 1)

                # Close real file handles before swapping broken files
                if backend._put_btrace_file is not None:
                    backend._put_btrace_file.close()
                if getattr(pw, "_mc6_wait_trace_file", None) is not None:
                    pw._mc6_wait_trace_file.close()

                # Inject OSError into trace file write -> PUT MUST still return [True, True], wait MUST still clear batch!
                class _BrokenFile:
                    def write(self, _s):
                        raise OSError("No space left on device")

                backend._put_btrace_file = _BrokenFile()
                backend._put_btrace_broken = False
                self.assertEqual(backend.put(["k4", "k5"], [[base], [base + 64]], [[64], [64]]), [True, True])
                self.assertTrue(backend._put_btrace_broken)

                pw._mc6_wait_trace_file = _BrokenFile()
                pw._mc6_wait_trace_broken = False
                pw._previous_save_batch = types.SimpleNamespace(done=done_evt)
                with mock.patch.dict(
                    sys.modules,
                    {"vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.runtime_config": rc},
                ):
                    pw.wait_for_previous_save()
                self.assertIsNone(pw._previous_save_batch)
                self.assertTrue(pw._mc6_wait_trace_broken)
            finally:
                for fh in (backend._put_btrace_file, getattr(pw, "_mc6_wait_trace_file", None)):
                    if fh is not None and hasattr(fh, "close"):
                        fh.close()

    def test_13_sleep_wake_verifier_rejects_missing_trace_and_failed_staged_put(self) -> None:
        """2nd-round Blocking #8: Zero false-pass on missing trace or failed staged PUT."""
        # Case 1: missing trace -> MUST fail!
        res_no_trace = evaluate_sleep_wake_trace(None, "smoke_tag", 16, 16)
        self.assertFalse(res_no_trace["passed"])
        self.assertEqual(res_no_trace["status"], "unverified_missing_trace")

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            # Case 2: staged=True but ok=False -> MUST fail!
            (tdir / "put_b_r0.jsonl").write_text(
                json.dumps({"tag": "smoke_tag", "rank": 0, "staged": True, "ok": False}) + "\n",
                encoding="utf-8",
            )
            res_fail = evaluate_sleep_wake_trace(tdir, "smoke_tag", 16, 16, min_recovered_ranks=1)
            self.assertFalse(res_fail["passed"])

            # Case 2b: HBM samples all missing -> MUST fail (v6.1.2 fix)!
            (tdir / "put_b_r0.jsonl").write_text(
                json.dumps({"tag": "smoke_tag2", "rank": 0, "staged": True, "ok": True}) + "\n",
                encoding="utf-8",
            )
            res_no_hbm = evaluate_sleep_wake_trace(tdir, "smoke_tag2", 16, 16, min_recovered_ranks=1)
            self.assertFalse(res_no_hbm["passed"])

            # Case 2c: Wrong rank set {0, 99} for min_recovered_ranks=2 -> MUST fail (v6.1.2 fix)!
            (tdir / "put_b_r99.jsonl").write_text(
                json.dumps({"tag": "smoke_tag2", "rank": 99, "staged": True, "ok": True}) + "\n",
                encoding="utf-8",
            )
            res_bad_ranks = evaluate_sleep_wake_trace(
                tdir, "smoke_tag2", 16, 16, hbm_before_mb=50000, hbm_during_mb=20000, min_recovered_ranks=2
            )
            self.assertFalse(res_bad_ranks["passed"])

            # Case 3: staged=True AND ok=True on exact expected rank set {0} + HBM drop -> PASS!
            (tdir / "put_b_r99.jsonl").unlink()
            res_ok = evaluate_sleep_wake_trace(
                tdir, "smoke_tag2", 16, 16, hbm_before_mb=50000, hbm_during_mb=20000, min_recovered_ranks=1
            )
            self.assertTrue(res_ok["passed"])

    def test_14_analyzer_exact_rank_set_and_matched_denominators(self) -> None:
        """2nd-round Blocking #10: Rank {0, 99} fails completeness; ok vs effective ms/block match."""
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            (tdir / "put_b_r0.jsonl").write_text(
                json.dumps({"event": "backend_put", "tag": "score_x", "rank": 0, "keys": 2, "ok_keys": 2, "staged": True, "total_ms": 10.0, "ok": True}) + "\n",
                encoding="utf-8",
            )
            (tdir / "put_b_r99.jsonl").write_text(
                json.dumps({"event": "backend_put", "tag": "score_x", "rank": 99, "keys": 2, "ok_keys": 1, "neg_codes": [-800], "staged": True, "total_ms": 10.0, "ok": False}) + "\n",
                encoding="utf-8",
            )
            out = analyze_v6(tdir, expected_ranks=2)
            m = out["scored_put_metrics"]["score_x"]
            self.assertFalse(m["rank_complete"])
            self.assertEqual(m["unexpected_ranks"], [99])
            # Req A (10ms, 2/2 ok) -> 10/2 = 5.0; All calls (20ms, 3 ok_keys) -> 20/3 = 6.667
            self.assertAlmostEqual(m["ok_calls_ms_per_block"], 5.0, places=3)
            self.assertAlmostEqual(m["effective_all_calls_ms_per_ok_block"], 6.667, places=3)

    def test_15_real_overlay_sending_thread_fatal_sync_propagates_to_wait_save(self) -> None:
        """v6.1.2 P0 FIX: Fatal MTE sync propagates through real kv_transfer.run() -> _fatal_error -> wait_for_previous_save()."""
        if _find_upstream_root() is None:
            self.skipTest("Upstream vllm_ascend not present")
        import queue

        kernel_mock = _ExactUpstreamKernelMock()
        seg_sizes = [64] * 64
        block_bytes = sum(seg_sizes)
        kv_buf = torch.zeros(4 * block_bytes, dtype=torch.uint8)
        base = int(kv_buf.data_ptr())
        addrs = [[base + (b * 64 + j) * 64 for j in range(64)] for b in range(2)]
        sizes = [list(seg_sizes) for _ in range(2)]
        store = _FakeMooncakeStore(return_code=0)
        fake_npu = _FakeNpuModule(fail_sync=False)

        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(torch, "npu", fake_npu, create=True),
            mock.patch.object(torch, "empty", side_effect=_make_cpu_torch_empty_patch()),
            mock.patch.object(mps, "_get_batch_memcpy_kernel", return_value=kernel_mock),
        ):
            tdp = Path(td)
            st = mps.MooncakePutStaging(
                capacity=4 * block_bytes + 65536,
                device=0,
                register_scratch_fn=store.register_buffer,
                unregister_scratch_fn=store.unregister_buffer,
            )
            st.register([base], [4 * block_bytes])
            backend = self._make_patched_backend_harness(tdp, store, st)
            assert fake_npu.last_stream is not None
            fake_npu.last_stream.fail_sync = True

            kt_path = tdp / "distributed/kv_transfer/kv_pool/ascend_store/kv_transfer.py"
            pw_path = tdp / "distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py"

            class _FakeReqMeta:
                def __init__(self, req_id: str, event_id: int):
                    self.req_id = req_id
                    self.event_id = event_id
                    self.token_len_chunk = 128

            class _FakeBatch:
                def __init__(self):
                    self.done = threading.Event()

            from put_queue_coalescer import PutQueueCoalescer

            kt_ns = {
                "Any": object,
                "KVCacheStoreBatch": _FakeBatch,
                "PutStagingFatalSyncError": mps.PutStagingFatalSyncError,
                "PutQueueCoalescer": PutQueueCoalescer,
                "ReqMeta": _FakeReqMeta,
                "logger": logging.getLogger("test_kt"),
                "queue": queue,
            }
            base_methods = _extract_class_methods(kt_path, "KVTransferThread", ["run"], kt_ns)
            send_methods = _extract_class_methods(
                kt_path,
                "KVCacheStoreSendingThread",
                ["_handle_request", "_handle_request_exception"],
                kt_ns,
            )
            SendCls = type("PatchedSendThread", (threading.Thread,), {**base_methods, **send_methods})

            send_th = SendCls()
            send_th.request_queue = queue.Queue()
            send_th._stopping = threading.Event()
            send_th._request_submit_lock = threading.Lock()
            send_th._fatal_error = None
            send_th.worker = None
            send_th.completed_events = {}
            send_th.completed_events_lock = threading.Lock()
            send_th._initialize_for_transfer = lambda: True
            send_th.is_live_store_job = lambda _r: True
            send_th.finish_store_job = lambda _r: 0
            send_th.set_finished_request = lambda _id: None
            send_th.record_saved_offset = lambda _r, _n: None
            send_th._clear_retry_token_ids = lambda _r: None
            send_th._remember_retry_token_ids = lambda _r: None
            send_th._handle_stored_request = lambda _r: backend.put(["k0", "k1"], addrs, sizes)

            def _raise_if_failed():
                if send_th._fatal_error is not None:
                    raise send_th._fatal_error

            send_th.raise_if_failed = _raise_if_failed

            batch = _FakeBatch()
            send_th.request_queue.put(_FakeReqMeta("r1", 101))
            send_th.request_queue.put(batch)
            send_th.start()
            send_th.join(timeout=3.0)

            self.assertFalse(send_th.is_alive(), "Send thread MUST exit on PutStagingFatalSyncError")
            self.assertIsInstance(send_th._fatal_error, mps.PutStagingFatalSyncError)
            self.assertEqual(len(store.calls), 0)

            # Foreground wait_for_previous_save() MUST raise PutStagingFatalSyncError even though batch.done is set!
            pw_methods = _extract_class_methods(
                pw_path,
                "BaseKVPoolWorker",
                ["_mc6_write_wait_trace", "wait_for_previous_save"],
                {
                    "SAVE_BATCH_FAILURE_POLL_INTERVAL_S": 0.01,
                    "json": json,
                    "logger": logging.getLogger("test_pw"),
                    "os": os,
                    "time": time,
                },
            )
            pw = type("PatchedPW", (), pw_methods)()
            pw.tp_rank = 0
            pw._previous_save_batch = batch
            pw.kv_send_thread = send_th
            with self.assertRaises(mps.PutStagingFatalSyncError):
                pw.wait_for_previous_save()

            # Any subsequent direct/staged backend.put() MUST ALSO be rejected with PutStagingFatalSyncError!
            with self.assertRaises(mps.PutStagingFatalSyncError):
                backend.put(["k2", "k3"], addrs, sizes)
            self.assertEqual(len(store.calls), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
