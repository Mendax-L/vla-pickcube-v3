"""Asynchronous rollout and residual SAC learner. See README.md for the action contract."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from queue import Queue, Full
from threading import Thread, Event, Barrier
from time import perf_counter as clock
import traceback
import torch
from torch.nn import functional as F
from backend import Toy, Mani, Frozen, Groups, Costs, payload_bytes
from sac import SAC, Replay, draw, net
from scheduler import Budget
from rolling import Rolling, read_config


def parse():
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--mode',choices=['toy','mani-zero','vla'],default='toy')
    p.add_argument('--algorithm',choices=['sac'],help='VLA learning requires explicit sac. For PPO use train_ppo.py.')
    p.add_argument('--checkpoint')
    p.add_argument('--task',default='Pick up the cube and move it to the goal.')
    p.add_argument('--layout',choices=['211','121','112','111'],default='111')
    p.add_argument('--gpu-order',default='0123',
                   help='permutation of job-visible GPU indices, in sim/infer/learn order')
    p.add_argument('--diagnose',action='store_true',
                   help='extra GPU barriers and wall time breakdown; exclude from rankings')
    p.add_argument('--image-transfer',choices=('fp32','uint8'),default='fp32',
                   help='host-to-VLA input dtype, keeping CPU residual features unchanged')
    p.add_argument('--single',action='store_true',help='co-locate 111 smoke test on cuda:0')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--envs',type=int,default=8)
    p.add_argument('--groups',type=int,choices=(1,2,4),default=1,
                   help='independent subgroups sharing the same total environment count')
    p.add_argument('--pipeline',action='store_true',
                   help='overlap simulation of group j+1 with inference for group j')
    p.add_argument('--steps',type=int,default=1024,help='total transitions including warmup')
    p.add_argument('--warmup',type=int,default=128)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--capacity',type=int,default=100000)
    p.add_argument('--sync',type=int,default=8)
    p.add_argument('--limit',type=int,default=16,help='high watermark in global updates')
    p.add_argument('--utd',default='1/4')
    p.add_argument('--scale',type=float,default=.25)
    p.add_argument('--eval-actor',type=Path,help='evaluate saved residual, no updates')
    p.add_argument('--base-only',action='store_true',help='evaluate base policy, no residual')
    p.add_argument('--rolling-config',type=Path,help='layer 4 rolling policy JSON')
    a=p.parse_args()
    if a.mode=='vla' and not (a.algorithm or a.base_only or a.eval_actor):
        p.error('name --algorithm sac explicitly, or use train_ppo.py for synchronous PPO')
    a.algorithm='base' if a.base_only else 'evaluation' if a.eval_actor else 'sac'
    if sorted(a.gpu_order)!=list('0123') or (a.layout=='111' and a.gpu_order!='0123'):
        p.error('--gpu-order requires a permutation of 0123 and nondefault order requires four GPUs')
    if a.image_transfer!='fp32' and a.mode!='vla':
        p.error('--image-transfer uint8 applies only to VLA inference')
    if a.single and (a.layout!='111' or a.mode=='toy'):
        p.error('single only supports GPU layout 111')
    if a.base_only and a.eval_actor:
        p.error('choose one evaluation mode')
    if a.mode=='vla' and not a.checkpoint:
        p.error('VLA requires a matching checkpoint')
    if a.mode=='toy' and a.layout!='111':
        p.error('toy has no GPU layout')
    if min(a.envs,a.sync,a.batch,a.limit)<1 or not 0<a.scale<=1:
        p.error('invalid sizes or residual scale')
    if a.capacity<max(a.batch,a.envs) or a.steps<=0 or a.steps%a.envs:
        p.error('check capacity and transition count')
    if not (a.base_only or a.eval_actor) and not (a.batch<=a.warmup<a.steps and a.warmup%a.envs==0):
        p.error('warmup must cover a batch and align with envs')
    if ('2' in a.layout and a.envs%2) or (a.layout=='112' and a.batch%2):
        p.error('even envs and global batch required for splitting')
    if a.pipeline and a.groups==1:
        p.error('--pipeline requires at least two independent groups')
    if any(a.envs%(a.groups*int(n)) for n in a.layout[:2]):
        p.error('each group must split evenly over both the simulation and inference devices')
    if a.rolling_config is not None:
        a.rolling_config=read_config(a,'sac')
    return a


def write_timeline(out,events,start):
    """Intersect two serial host lanes, including IPC. This is not kernel time."""
    events.sort(key=lambda row:row[3])
    with (out/'timeline.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('cycle group stage start_s end_s batch version done_count'.split())
        for i,g,stage,b,e,n,v,d in events:
            w.writerow((i,g,stage,b-start,e-start,n,v,d))
    sim=[(x[3],x[4]) for x in events if x[2]=='step']
    infer=[(x[3],x[4]) for x in events if x[2] in ('infer','reset_infer')]
    i=j=0
    overlap=0.
    while i<len(sim) and j<len(infer):
        a,b=sim[i]
        c,d=infer[j]
        overlap+=max(0.,min(b,d)-max(a,c))
        if b<=d:
            i+=1
        else:
            j+=1
    sim_time=sum(e-b for b,e in sim)
    infer_time=sum(e-b for b,e in infer)
    shorter=min(sim_time,infer_time)
    return dict(rollout_overlap_s=overlap,rollout_overlap_fraction=overlap/shorter if shorter else 0.,
                rollout_step_s=sim_time,rollout_infer_s=infer_time,
                reset_infer_samples=sum(x[5] for x in events if x[2]=='reset_infer'))


def run(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'config.json').write_text(json.dumps(vars(a),default=str,indent=2))
    sim,inf,learn=map(int,a.layout)
    cpu=a.mode=='toy'
    evaluation=bool(a.base_only or a.eval_actor)
    if not cpu and torch.cuda.device_count()<(1 if a.single else sim+inf+learn):
        raise RuntimeError('not enough visible CUDA devices for this placement')
    # Do not rewrite CUDA_VISIBLE_DEVICES. Each integer is job-relative.
    ids=[0,0,0] if a.single else list(map(int,a.gpu_order[:sim+inf+learn]))
    sim_ids=ids[:sim]
    infer=[torch.device('cuda',g) for g in ids[sim:sim+inf]]
    devs=[torch.device('cpu')] if cpu else [torch.device('cuda',g) for g in ids[sim+inf:]]
    roles={}
    if not cpu:
        for g in set(ids):
            d=torch.device('cuda',g)
            # Include unexpected parent allocations on simulation-only devices.
            names=[]
            if d in infer and a.mode=='vla':
                names.append('inference')
            if d in devs:
                names.append('learner')
            roles[d]='+'.join(names) or 'parent_other'
    costs=Costs() if a.diagnose else None
    act=2 if cpu else 8
    width=(2 if cpu else 9)+48+act
    if costs:
        t0=clock()
    model=SAC(width,act,devs,costs)
    if not cpu:
        torch.cuda.manual_seed_all(a.seed)
    if a.eval_actor:
        model.actor.load_state_dict(torch.load(a.eval_actor,map_location=devs[0],weights_only=True))
    if costs:
        costs.add('sac_startup',t0,1,devs)
    base=Frozen(infer,a.checkpoint,a.task,costs) if a.mode=='vla' else None
    group_size=a.envs//a.groups
    def build(g):
        seed=a.seed+g*group_size
        return Toy(group_size,seed) if cpu else Mani(sim_ids,group_size,seed,costs,g)
    env=Groups(build,a.groups,a.pipeline)
    # Each thread only appends to its own list. Write the CSV after timing.
    rollout_events=[]
    learner_events=[]
    replay=Replay(a.capacity,a.seed)
    budget=Budget(a.warmup,a.utd)
    replay_age=0.
    mailbox=Queue(maxsize=2)
    halt=Event()
    # The second rendezvous holds collection until replay debt is fully paid
    # and all active routes have been set. No worker crosses the cut early.
    rolling=None
    if getattr(a,'rolling_config',None):
        try:
            rolling=Rolling(a,base,model,roles)
        except BaseException:
            env.close()
            base.close()
            raise
    gate=Barrier(2,timeout=600) if rolling else None
    def snapshot():
        if costs:
            begin=clock()
        state={k:v.detach().cpu().clone() for k,v in model.actor.state_dict().items()}
        if costs:
            costs.add('policy_snapshot',begin,1,(devs[0],),payload_bytes(state.values()))
        return state
    latest=(0,snapshot())
    local=net(width,act*2).eval()
    rng=torch.Generator().manual_seed(a.seed+7)

    def put(item):
        if costs:
            begin=clock()
        while not halt.is_set():
            try:
                mailbox.put(item,timeout=.2)
                if costs:
                    costs.add('queue_put',begin,a.envs)
                return
            except Full:
                continue

    def encode(obs):
        q,pixels=obs
        if costs:
            begin=clock()
        raw=pixels.permute(0,3,1,2)
        image=raw.float()/255
        feat=F.adaptive_avg_pool2d(image,(4,4)).flatten(1)
        if costs:
            costs.add('cpu_image_features',begin,len(q))
        source=raw if a.image_transfer=='uint8' else image
        action=base(q,source) if base else (-q).clamp(-1,1) if cpu else torch.zeros(len(q),act)
        return torch.cat((q,feat,action),1)

    @torch.no_grad()
    def collect():
        try:
            initial=[]
            for g,part in enumerate(env.envs):
                if costs:
                    costs.set_position(-1,g)
                begin=clock()
                initial.append(encode(part.obs()))
                rollout_events.append((-1,g,'init',begin,clock(),group_size,0,0))
            s=torch.cat(initial)
            version=-1
            for cycle in range(a.steps//a.envs):
                if halt.is_set():
                    return
                if rolling:
                    cycle_start=clock()
                    rolling.arm()
                if costs:
                    costs.set_position(cycle,-1)
                v,weights=latest
                if version!=v:
                    if costs:
                        begin=clock()
                    local.load_state_dict(weights)
                    if costs:
                        costs.add('policy_install_cpu',begin,1,payload=payload_bytes(weights.values()))
                    version=v
                begin=clock()
                z=torch.zeros_like(s[:,-act:]) if a.base_only else draw(local,s,rng,evaluation)[0]
                action=(s[:,-act:]+a.scale*z).clamp(-1,1)
                act_end=clock()
                if costs:
                    costs.add('cpu_residual',begin,a.envs)
                rollout_events.append((cycle,-1,'act',begin,act_end,a.envs,v,0))
                elapsed=[act_end-begin,0.]
                def record(g,stage,b,e,n,d):
                    # The step callback precedes both encodes for this group.
                    if costs and stage=='step':
                        costs.set_position(cycle,g)
                    elapsed[int(stage!='step')]+=e-b
                    rollout_events.append((cycle,g,stage,b,e,n,v,d))
                r,ns,t,tr,success,following=env.advance(action,encode,record)
                if costs:
                    costs.set_position(cycle,-1)
                done=t|tr
                fields=(s,z,r[:,None],ns,t[:,None],tr[:,None],torch.full((len(s),1),v))
                service_s=clock()-cycle_start if rolling else 0.
                put((fields,int(done.sum()),int((success & done).sum()),*elapsed,service_s))
                s=following
                if rolling and (cycle+1)*a.envs % rolling.cfg['window']==0:
                    gate.wait()
                    gate.wait()
        except BaseException:
            put(traceback.format_exc())

    thread=Thread(target=collect,daemon=True)
    episodes=wins=0
    reward=sample_time=train_time=step_time=encode_time=wait=0.
    losses=[None,None]
    app_start=datetime.now(timezone.utc).isoformat(timespec='microseconds')
    start=clock()
    measured=start
    if rolling:
        rolling.begin(start)
        win_collect=win_learn=previous_wait=0.
    thread.start()
    try:
        with (a.out/'trace.csv').open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow('seconds inserted updates pending policy_version behavior_version episodes success reward_sum wait_s sample_s train_s step_s encode_reset_s mean_sample_version_age pi_loss q_loss high_trigger'.split())
            for inserted in range(a.envs,a.steps+1,a.envs):
                cycle=inserted//a.envs-1
                if costs:
                    costs.set_position(cycle,-1)
                high=False
                before=clock()
                item=mailbox.get(timeout=600)
                wait+=clock()-before
                if costs:
                    costs.add('queue_get',before,a.envs)
                if isinstance(item,str):
                    raise RuntimeError(item)
                fields,ends,ok,dt,de,service_s=item
                boundary=rolling and inserted % rolling.cfg['window']==0
                if boundary:
                    gate.wait()
                if rolling:
                    win_collect+=service_s
                    work_start=clock()
                step_time+=dt
                encode_time+=de
                episodes+=ends
                wins+=ok
                reward+=fields[2].sum().item()
                if not evaluation:
                    if costs:
                        t0=clock()
                    replay.add(*fields)
                    if costs:
                        costs.add('replay_insert',t0,a.envs,payload=payload_bytes(fields))
                    budget.insert(a.envs)
                    if inserted==a.warmup:
                        measured=clock()
                    # At high watermark stop consuming the bounded queue until half drained.
                    high=budget.pause_producer(a.limit)
                    floor=0 if boundary or inserted==a.steps else a.limit//2 if high else max(0,budget.pending-1)
                    while budget.pending>floor:
                        t0=clock()
                        batch=replay.sample(a.batch)
                        if costs:
                            costs.add('replay_sample',t0,a.batch,payload=payload_bytes(batch))
                        replay_age=latest[0]-batch[-1].float().mean().item()
                        t1=clock()
                        losses=model.update(batch)
                        t2=clock()
                        learner_events.append((cycle,-1,'sample',t0,t1,a.batch,latest[0],0))
                        learner_events.append((cycle,-1,'learn',t1,t2,a.batch,latest[0],0))
                        sample_time+=t1-t0
                        train_time+=t2-t1
                        budget.complete()
                        if budget.done%a.sync==0:
                            latest=(latest[0]+1,snapshot())
                if rolling:
                    win_learn+=clock()-work_start
                w.writerow([clock()-start,inserted,budget.done,budget.pending,latest[0],
                    fields[-1][0].item(),episodes,wins,reward,wait,sample_time,train_time,
                    step_time,encode_time,replay_age,*losses,int(high)])
                f.flush()
                if boundary:
                    rolling.finish(cycle=cycle,version=latest[0],updates=budget.done,
                                   pending=budget.pending,collect_s=win_collect,learn_s=win_learn,
                                   wait_s=wait-previous_wait,events=learner_events)
                    win_collect=win_learn=0.
                    previous_wait=wait
                    gate.wait()
        end=clock()
        app_end=datetime.now(timezone.utc).isoformat(timespec='microseconds')
        assert budget.pending==0
        # The last queue_put may be logged just after the consumer wakes up.
        thread.join()
        (costs or Costs()).save(a.out,start,roles,env,a.diagnose)
        if not evaluation:
            torch.save(snapshot(),a.out/'actor.pt')
        timing=write_timeline(a.out,rollout_events+learner_events,start)
        report=dict(mode=a.mode,layout=a.layout,single=a.single,evaluation=evaluation,transitions=a.steps,
            algorithm=a.algorithm,policy_regime='inference_only' if evaluation else 'off_policy',
            app_start_utc=app_start,app_end_utc=app_end,gpu_order=a.gpu_order,
            diagnose=a.diagnose,image_transfer=a.image_transfer,
            groups=a.groups,pipeline=a.pipeline,**timing,
            updates=budget.done,seconds=end-start,post_warmup_s=end-measured,
            transitions_s=(a.steps-(0 if evaluation else a.warmup))/(end-measured),
            updates_s=budget.done/(end-measured),episodes=episodes,successes=wins,
            success_rate=wins/episodes if episodes else None,mean_step_reward=reward/a.steps)
        if rolling:
            report.update(rolling.summary())
        (a.out/'summary.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(report))
    finally:
        halt.set()
        if gate:
            gate.abort()
        thread.join()
        env.close()
        if base:
            base.close()


if __name__=='__main__':
    run(parse())
