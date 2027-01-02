"""Pair native AsterMind and projected TP8 using identical serialized input."""
import argparse, json, os, resource
from contextlib import ExitStack
from types import SimpleNamespace
from pathlib import Path
from time import perf_counter as clock
from experiments.kernel_replay.scenes import scene
from astermind.builder.config import SimulationConfig
from astermind.builder.config.onboard import OnboardProfile
from astermind.workload import Payload
from astermind.engine.simulation import Simulation
from astermind.engine.compute.batch_executor import RuntimeBatchExecutor
from astermind.engine.compute.detail_bridge import DetailBridge
from astermind.engine.clock import TICKS_PER_SECOND

p = argparse.ArgumentParser()
p.add_argument("case", choices=["fixture","share","energy","pipeline"])
p.add_argument("backend", choices=["ref","trial","native","detail"])
p.add_argument("destination",type=Path)
p.add_argument("--slice", type=Path)
p.add_argument("--catalog",type=Path)
a = p.parse_args()
out = a.destination.resolve()
out.mkdir(exist_ok=False, parents=True)
pp = 2 if a.case=="pipeline" else 1
cfg = scene(SimpleNamespace(tp=8,pp=pp,steps=12,cells=1,delivery="first_then_rest",isl=100,
                 workload=None,prefix_caching=True,horizon_seconds=600))
c=cfg["cells"][0]
c.update(max_requests=32, kv_block_size_tokens=16, enable_chunked_prefill=True)
cfg.update(energy=dict(enabled=a.case=="energy",record_batches=a.case=="energy"),cell_selection="least_loaded")
cfg["physical"]["links"][0].update(bandwidth_gbps=100)
if a.backend=="detail":cfg["compute_mode"]="detail_mode"
if a.case=="share":
    if not a.slice:
        p.error("share requires --slice session_requests.jsonl or a JSON array")
    with a.slice.open(encoding="utf8") as stream:
        source = map(json.loads, stream) if a.slice.suffix == ".jsonl" else json.load(stream)
        rows = [r for r in source if 43202 <= r["arrival_time_s"] < 43204]
    if not rows or len({r["session_id"] for r in rows}) != len(rows):
        p.error("the paired cold-start slice expects independent, nonempty sessions")
    cfg["requests"]=[]
    for r in rows:
        # A cold prefix outside the test interval has to be uploaded in full.
        n=r["prompt_tokens"]
        size=r["input_bytes"]+round(3.985845*r["context_tokens_before_turn"])
        app=Payload(text_input_bytes=size,text_output_bytes=r["output_bytes"],input_estimated=True,
                    output_estimated=False)
        cfg["requests"].append(dict(id=r["request_id"],session_id=r["session_id"],context_id=r["request_id"],
            user_device="gateway",arrival_ns=round((r["arrival_time_s"]-43202)*1e9),
            input_tokens=n,output_tokens=r["output_tokens"],input_bytes=size,
            replay=dict(user_region_id=r["user_region_id"],gateway_id="gateway",history_limit=0,
            output_bytes=r["output_bytes"],onboard=OnboardProfile().compile(app,n).model_dump())))
else:
    inputs={"fixture":[(0,128,24),(1,2048,22),(2,31,20),(3,127,18)],
            "energy":[(0,64,4)],"pipeline":[(0,256,10),(1,84,8)]}[a.case]
    cfg["requests"]=[dict(id=f"q{i}",user_device="gateway",arrival_ns=at*1000,
                         input_tokens=q,output_tokens=o,input_bytes=4*q) for i,(at,q,o) in enumerate(inputs)]
(out/"case.json").write_text(json.dumps(cfg))
if a.backend in ("trial", "native"):
    cfg["fast_backend"]="unsure"
    if a.catalog:
        os.environ["SYSPRISM_CATALOG"]=str(a.catalog.resolve())
spec=SimulationConfig.model_validate(cfg)
measure=[]
original=DetailBridge.predict
def priced(self,old,step,*args,**kw):
    t=clock()
    plan=original(self,old,step,*args,**kw)
    measure.append(dict(ids=[r.request_id for r in step.schedule.requests],
        rows=[[r.phase,r.scheduled_tokens,r.computed_tokens] for r in step.schedule.requests],
        prediction=clock()-t))
    return plan
DetailBridge.predict=priced
begin=RuntimeBatchExecutor.start_batch
finish=RuntimeBatchExecutor._publish_completed_batch
def started(self,*args,**kw):
    self._origin=self.loop.now_s.ticks
    return begin(self,*args,**kw)
def finished(self,record,*args,**kw):
    if measure:
        measure[-1].update(duration=self.loop.now_s.ticks-self._origin)
        if len(measure)%50==0: print("batch",len(measure),round(clock()-t,2),flush=True)
    return finish(self,record,*args,**kw)
RuntimeBatchExecutor.start_batch=started
RuntimeBatchExecutor._publish_completed_batch=finished
with ExitStack() as stack:
    kwargs={}
    if a.backend in ("trial","native"):
        kwargs["replay_output_dir"]=out/"trace"
    t=clock()
    sim=stack.enter_context(Simulation(spec, **kwargs))
    if a.backend == "native":
        path=Path(sim._decode_options)
        path.write_text(json.dumps(dict(json.loads(path.read_bytes()),scheduler="native")))
    if a.backend != "detail":
        from astermind.engine.compute.offline.summary import FastSummary
        FastSummary.for_offline(sim, count_communication_events=True)
    boot=clock()-t
    t=clock()
    result=sim.run()
    wall=clock()-t
    state={rid:{k:v.get(k) for k in ("first_token_received_ns","last_token_received_ns","status","failure_reason")} for rid,v in sim.state.items()}
    cell=next(iter(sim.cells.values()))
    bridge=getattr(cell.execution,"sysprism_detail",None)
    print("done",round(boot,3),round(wall,3),state,flush=True)
    summary=dict(boot=boot,wall=wall,status=result["status"],state=state,
        ticks=TICKS_PER_SECOND,stats=getattr(bridge,"stats",{}),
        measurement=result.get("measurement"),energy=result.get("cell_energy"),energy_batches=result.get("energy_batches"),
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (out/"summary.json").write_text(json.dumps(summary,default=str))
    (out/"batches.json").write_text(json.dumps(measure))
