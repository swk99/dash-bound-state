import numpy as np
from engine import ProposedStatefulEngine, RedisFetchBaselineEngine, InMemoryRecomputeEngine
from redis_state import RedisWindowWriter
import time
LUA = '''local w=tonumber(ARGV[2]); if not w or w<1 or w~=math.floor(w) then return redis.error_reply('invalid W') end; redis.call('LPUSH',KEYS[1],ARGV[1]); redis.call('LTRIM',KEYS[1],0,w-1); return redis.call('LINDEX',KEYS[1],0)'''
class LatestEngine:
    def __init__(self, wrapper, rds, fused=False):
        self.wrapper,self.rds,self.fused=wrapper,rds,fused
        self.writer=RedisWindowWriter(rds)
        self.script=rds.register_script(LUA)
    def process_tick(self,symbol,feat):
        start=time.perf_counter_ns(); key='dash:state:'+symbol
        payload=np.asarray(feat,dtype=np.float32).reshape(6).tobytes(); w=self.wrapper.lookback_w
        if self.fused: raw=self.script(keys=[key],args=[payload,w])
        else:
            self.writer.push(key,payload,w); raw=self.rds.lindex(key,0)
        if raw is None or len(raw)!=24: raise ValueError('invalid Redis payload')
        x=np.frombuffer(raw,dtype=np.float32); state=(time.perf_counter_ns()-start)/1e6
        y,p1,p2,b1,b2=self.wrapper.predict_hierarchical_timed(x)
        return dict(yhat=int(y),stage2_fired=p2 is not None,A_ms=state,B1_ms=b1,B2_ms=b2,total_ms=(time.perf_counter_ns()-start)/1e6)
