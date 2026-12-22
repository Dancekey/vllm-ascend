# SPDX-License-Identifier: Apache-2.0
"""Lightweight file/env runtime config for Mooncake PUT-Only v6.

Production uses a single default-OFF switch (`mooncake_put_staging_enable`).
During benchmarking, `MC6_RUNTIME_CFG_FILE` allows zero-reload live A/B toggling
across all 16 TP workers with <1us mtime-cached lookups.
"""

from __future__ import annotations

import json
import os
from typing import Any

_CACHE_PATH: str = ""
_CACHE_MTIME_NS: int = -1
_CACHE_DATA: dict[str, Any] = {}


def _load_runtime_cfg() -> dict[str, Any]:
    global _CACHE_PATH, _CACHE_MTIME_NS, _CACHE_DATA
    path = os.getenv("MC6_RUNTIME_CFG_FILE", "").strip()
    if not path:
        return {}
    try:
        st = os.stat(path)
    except OSError:
        return {}
    if path == _CACHE_PATH and st.st_mtime_ns == _CACHE_MTIME_NS:
        return _CACHE_DATA
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            _CACHE_PATH = path
            _CACHE_MTIME_NS = st.st_mtime_ns
            _CACHE_DATA = data
            return data
    except Exception:
        return _CACHE_DATA if path == _CACHE_PATH else {}
    return {}


def reset_runtime_cfg_cache() -> None:
    global _CACHE_PATH, _CACHE_MTIME_NS, _CACHE_DATA
    _CACHE_PATH = ""
    _CACHE_MTIME_NS = -1
    _CACHE_DATA = {}


def get_cfg_str(key: str, env_name: str, default: str) -> str:
    data = _load_runtime_cfg()
    if key in data and data[key] is not None:
        return str(data[key]).strip()
    raw = os.getenv(env_name)
    return raw.strip() if raw is not None else default


def get_cfg_bool(key: str, env_name: str, default: bool) -> bool:
    data = _load_runtime_cfg()
    if key in data and data[key] is not None:
        val = data[key]
        if isinstance(val, bool):
            return val
        return str(val).strip().lower() in ("1", "true", "yes", "on")
    raw = os.getenv(env_name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def get_cfg_int(key: str, env_name: str, default: int) -> int:
    data = _load_runtime_cfg()
    if key in data and data[key] is not None:
        try:
            return int(data[key])
        except (TypeError, ValueError):
            return default
    raw = os.getenv(env_name)
    if raw is None:
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default
