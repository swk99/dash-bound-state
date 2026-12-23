"""B3/B4 state-access paths for the distributed study (Dec 2026).

Same output contract as engine.py (A_ms = state time, total_ms = whole tick).
Both keep exactly the same Redis list as A/B1 (LPUSH + LTRIM to W).
Only defined for non-sequence models; sequence models need the full window (B1).
"""
from __future__ import annotations

import time
from typing import Any, Dict

import numpy as np
import redis

from engine import _from_redis_bytes, _to_feat_vec
from redis_state import LUA_PUSH_TRIM, RedisWindowWriter

# Same validation and list layout as LUA_PUSH_TRIM, plus the newest entry returned.
LUA_PUSH_TRIM_HEAD = """
local w = tonumber(ARGV[2])
if not w or w < 1 or w ~= math.floor(w) then
    return redis.error_reply('window must be a positive integer')
end
redis.call('LPUSH', KEYS[1], ARGV[1])
redis.call('LTRIM', KEYS[1], 0, w - 1)
return redis.call('LINDEX', KEYS[1], 0)
"""


class _NonSeqEngine:
    engine_name = ""

    def __init__(self, wrapper, rds: redis.Redis):
        if getattr(wrapper, "model_type", None) == "LSTM":
            raise ValueError(f"{self.engine_name} is defined for non-sequence models only")
        self.wrapper = wrapper
        self.rds = rds

    def _finish(self, x, t_start, state_ms, tau, force_stage2) -> Dict[str, Any]:
        yhat, p1, p2, b1_ms, b2_ms = self.wrapper.predict_hierarchical_timed(
            x, tau=tau, force_stage2=force_stage2
        )
        return {
            "engine": self.engine_name,
            "yhat": int(yhat),
            "A_ms": float(state_ms),
            "B1_ms": float(b1_ms),
            "B2_ms": float(b2_ms),
            "stage2_fired": p2 is not None,
            "total_ms": float((time.perf_counter_ns() - t_start) / 1e6),
        }


class LatestFetchEngine(_NonSeqEngine):
    """B3: Lua update, then a separate LINDEX 0 (two round trips, one 24-byte reply)."""

    engine_name = "B3_LatestFetch"

    def __init__(self, wrapper, rds):
        super().__init__(wrapper, rds)
        self.writer = RedisWindowWriter(rds)

    def process_tick(self, symbol, feat_vec, tau=None, force_stage2=False):
        t_start = time.perf_counter_ns()
        key = f"dash:state:{symbol}"
        feat = _to_feat_vec(feat_vec)
        t0 = time.perf_counter_ns()
        self.writer.push(key, feat.tobytes(), int(self.wrapper.lookback_w))
        raw = self.rds.lindex(key, 0)
        if raw is None:
            raise RuntimeError(f"state missing after update: {key}")
        x = _from_redis_bytes(raw)
        state_ms = (time.perf_counter_ns() - t0) / 1e6
        return self._finish(x, t_start, state_ms, tau, force_stage2)


class FusedLuaEngine(_NonSeqEngine):
    """B4: one Lua call updates the window and returns the newest entry (one round trip)."""

    engine_name = "B4_FusedLua"

    def __init__(self, wrapper, rds):
        super().__init__(wrapper, rds)
        # redis-py Script caches the SHA and recovers from NOSCRIPT.
        self.script = rds.register_script(LUA_PUSH_TRIM_HEAD)

    def process_tick(self, symbol, feat_vec, tau=None, force_stage2=False):
        t_start = time.perf_counter_ns()
        key = f"dash:state:{symbol}"
        feat = _to_feat_vec(feat_vec)
        t0 = time.perf_counter_ns()
        raw = self.script(keys=[key], args=[feat.tobytes(), int(self.wrapper.lookback_w)])
        if raw is None:
            raise RuntimeError(f"state missing after update: {key}")
        x = _from_redis_bytes(raw)
        state_ms = (time.perf_counter_ns() - t0) / 1e6
        return self._finish(x, t_start, state_ms, tau, force_stage2)

# B5 has the same update and reply semantics as B1, but one exchange as in B4.
# Reuse the validation and mutation of B4 verbatim.
LUA_PUSH_TRIM_WINDOW = LUA_PUSH_TRIM_HEAD.replace(
    "return redis.call('LINDEX', KEYS[1], 0)",
    "return redis.call('LRANGE', KEYS[1], 0, w - 1)",
)


class FusedWindowEngine(_NonSeqEngine):
    """B5: atomic update + full-window read; identical decode to B1."""

    engine_name = "B5_FusedWindow"

    def __init__(self, wrapper, rds):
        super().__init__(wrapper, rds)
        self.script = rds.register_script(LUA_PUSH_TRIM_WINDOW)

    def process_tick(self, symbol, feat_vec, tau=None, force_stage2=False):
        t_start = time.perf_counter_ns()
        W = int(self.wrapper.lookback_w)
        key = f"dash:state:{symbol}"
        feat = _to_feat_vec(feat_vec)
        t0 = time.perf_counter_ns()
        raw_list = self.script(keys=[key], args=[feat.tobytes(), W])[::-1]
        if not raw_list:
            raise RuntimeError(f"state missing after update: {key}")
        window = np.stack([_from_redis_bytes(b) for b in raw_list])
        state_ms = (time.perf_counter_ns() - t0) / 1e6
        return self._finish(window[-1], t_start, state_ms, tau, force_stage2)


class _PipelinedEngine(_NonSeqEngine):
    """Same two commands as B3/B1 (update script, then read), sent in one non-transactional pipeline.

    EVALSHA is queued directly. Queuing a redis-py Script object instead makes every
    execute() issue SCRIPT EXISTS first, which would add a second round trip.
    The server may interleave other clients between the two commands; each stream has
    one writer here, so the reply still reflects this update.
    """

    def __init__(self, wrapper, rds):
        super().__init__(wrapper, rds)
        self.sha = rds.script_load(LUA_PUSH_TRIM)

    def _exchange(self, key, payload, W, read_to_queue):
        pipe = self.rds.pipeline(transaction=False)
        pipe.evalsha(self.sha, 1, key, payload, W)
        read_to_queue(pipe)
        return pipe.execute()[1]  # raises on any command error, including NOSCRIPT


class PipelinedLatestEngine(_PipelinedEngine):
    """B6: update + LINDEX 0 in one pipeline (one round trip, one 24-byte vector)."""

    engine_name = "B6_PipelinedLatest"

    def process_tick(self, symbol, feat_vec, tau=None, force_stage2=False):
        t_start = time.perf_counter_ns()
        W = int(self.wrapper.lookback_w)
        key = f"dash:state:{symbol}"
        feat = _to_feat_vec(feat_vec)
        t0 = time.perf_counter_ns()
        raw = self._exchange(key, feat.tobytes(), W, lambda p: p.lindex(key, 0))
        if raw is None:
            raise RuntimeError(f"state missing after update: {key}")
        x = _from_redis_bytes(raw)
        state_ms = (time.perf_counter_ns() - t0) / 1e6
        return self._finish(x, t_start, state_ms, tau, force_stage2)


class PipelinedWindowEngine(_PipelinedEngine):
    """B7: update + LRANGE in one pipeline (one round trip, full window; decode as in B1)."""

    engine_name = "B7_PipelinedWindow"

    def process_tick(self, symbol, feat_vec, tau=None, force_stage2=False):
        t_start = time.perf_counter_ns()
        W = int(self.wrapper.lookback_w)
        key = f"dash:state:{symbol}"
        feat = _to_feat_vec(feat_vec)
        t0 = time.perf_counter_ns()
        raw_list = self._exchange(key, feat.tobytes(), W, lambda p: p.lrange(key, 0, W - 1))[::-1]
        if not raw_list:
            raise RuntimeError(f"state missing after update: {key}")
        window = np.stack([_from_redis_bytes(b) for b in raw_list])
        state_ms = (time.perf_counter_ns() - t0) / 1e6
        return self._finish(window[-1], t_start, state_ms, tau, force_stage2)
