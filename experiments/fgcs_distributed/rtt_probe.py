"""Baseline RTT distribution to a Redis host (PING), recorded separately from the experiments."""
import argparse
import socket
import time

import pandas as pd
import redis

a = argparse.ArgumentParser()
a.add_argument("--redis-host", required=True)
a.add_argument("--redis-port", type=int, default=6379)
a.add_argument("--placement", required=True)
a.add_argument("--campaign", required=True)
a.add_argument("--n", type=int, default=20000)
a.add_argument("--out", required=True)
a = a.parse_args()

r = redis.Redis(host=a.redis_host, port=a.redis_port)
for _ in range(500):  # warm the connection
    r.ping()
rtt = []
for _ in range(a.n):
    t0 = time.perf_counter_ns()
    r.ping()
    rtt.append(time.perf_counter_ns() - t0)
pd.DataFrame({"campaign_id": a.campaign, "placement": a.placement, "vm": socket.gethostname(),
              "redis_host": a.redis_host, "probe": range(a.n), "rtt_ns": rtt}).to_parquet(a.out, index=False)
print(f"{a.placement}: median {sorted(rtt)[a.n // 2] / 1e3:.1f} us")
