"""Vector environments and frozen policy interface. No hardware robot calls."""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import multiprocessing as mp
import os
from threading import local
from time import perf_counter as clock, sleep
import traceback
import torch
from torch.nn import functional as F


class Costs:
    """Opt-in wall times. Perf-counter is monotonic and shared on the Linux node.

    GPU intervals include dispatch, compute, data movement and waits at the end
    barrier, so use these for attribution only. Never add overlapping lanes.
    """
    def __init__(self):
        self.rows=[]
        # Collector, simulation lane, inference pool and learner can progress
        # independently. A shared mutable cycle would mislabel overlapping work.
        self.context=local()

    def set_position(self,cycle,group):
        self.context.position=(cycle,group)

    def position(self):
        return getattr(self.context,'position',(-1,-1))

    def add(self,name,t0,items,devices=(),payload=0):
        for d in devices:
            if d.type=='cuda':
                torch.cuda.synchronize(d)
        t1=clock()
        location='+'.join(map(str,devices)) or 'cpu'
        self.rows.append((name,os.getpid(),location,t0,t1,payload,items,*self.position()))

    @staticmethod
    def memory(device,role,group=-1):
        # Local process peaks are not simultaneous across processes.
        p=torch.cuda.get_device_properties(device)
        return dict(pid=os.getpid(),role=role,device=str(device),group=group,
                    uuid=str(getattr(p,'uuid','unknown')),total_bytes=p.total_memory,
                    allocated_bytes=torch.cuda.memory_allocated(device),
                    reserved_bytes=torch.cuda.memory_reserved(device),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device))

    @classmethod
    def process_memory(cls,roles,group=-1):
        if not roles:
            return []  # Toy must never initialize CUDA.
        devices=dict(roles)
        # A third-party loader can touch a default device other than the assigned
        # one. Only add such a device if this process's allocator recorded a peak.
        for index in range(torch.cuda.device_count()):
            device=torch.device('cuda',index)
            if device not in devices and (torch.cuda.max_memory_allocated(device)
                                           or torch.cuda.max_memory_reserved(device)):
                devices[device]='simulation_other' if group>=0 else 'parent_other'
        return [cls.memory(d,role,group) for d,role in devices.items()]

    def save(self,out,start,roles,groups,diagnose):
        mem=self.process_memory(roles)
        for env in groups.envs:
            if isinstance(env,Mani):
                for conn,_ in env.pool:
                    conn.send(('report',None))
                    if not conn.poll(60):
                        raise TimeoutError('simulation diagnostics timeout')
                    result=conn.recv()
                    if isinstance(result,str):
                        raise RuntimeError(result)
                    rows,snapshots=result
                    self.rows.extend(rows)
                    mem.extend(snapshots)
        (out/'memory.json').write_text(json.dumps({
            'scope':'Process-local torch CUDA allocator lifetime peaks including startup. '
                    'Do not sum peaks. Excludes external allocations such as SAPIEN.',
            'process_devices':mem},indent=2))
        if not diagnose:
            return
        with (out/'costs.csv').open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow('phase pid device start_s end_s elapsed_ms payload_bytes items cycle group'.split())
            for name,pid,device,b,e,payload,n,cycle,group in sorted(self.rows,key=lambda row:row[3]):
                w.writerow([name,pid,device,b-start,e-start,(e-b)*1000,payload,n,cycle,group])


def payload_bytes(tensors):
    return sum(t.numel()*t.element_size() for t in tensors)


class Toy:
    """Small CPU reaching task only for software validation."""
    def __init__(self,n,seed):
        self.rng=torch.Generator().manual_seed(seed)
        self.pos=torch.zeros(n,2)
        self.age=torch.zeros(n,dtype=torch.long)
        self.reset(torch.ones(n,dtype=torch.bool))

    def reset(self,mask):
        self.pos[mask]=torch.rand((int(mask.sum()),2),generator=self.rng)*2-1
        self.age[mask]=0
        return self.obs()

    def obs(self):
        return self.pos.clone(),torch.zeros(len(self.pos),8,8,3,dtype=torch.uint8)

    def step(self,a):
        self.pos += .12*a
        self.age += 1
        distance=self.pos.norm(dim=1)
        success=distance<.08
        return self.obs(),-distance,success,self.age>=25,success

    def close(self):
        pass


def worker(conn,gpu,n,seed,diagnose=False,group=0):
    """Each GPU simulator runs in a separate process. Send CPU arrays, no CUDA IPC."""
    env=None
    try:
        torch.cuda.set_device(gpu)
        import gymnasium as gym
        import mani_skill.envs
        costs=Costs() if diagnose else None
        gpu_device=torch.device('cuda',gpu)
        devices=(gpu_device,)
        cycle=-1
        if costs:
            costs.set_position(cycle,group)
            start=clock()
        env=gym.make('PickCube-v1',robot_uids='panda',num_envs=n,
            obs_mode='rgb',control_mode='pd_joint_delta_pos',reward_mode='normalized_dense',
            sim_config=dict(control_freq=20),max_episode_steps=50,
            sim_backend=f'physx_cuda:{gpu}',render_backend=f'sapien_cuda:{gpu}')
        assert env.action_space.shape[-1]==8 and env.unwrapped.control_freq==20
        def send_observation(obs,*extra):
            q=obs['agent']['qpos']
            rgb=obs['sensor_data']['base_camera']['rgb']
            assert q.shape==(n,9) and rgb.shape==(n,128,128,3) and rgb.dtype==torch.uint8
            values=(q,rgb,*(x.reshape(n) for x in extra))
            if costs:
                before=clock()
            result=tuple(x.cpu().numpy() for x in values)
            if costs:
                transferred=payload_bytes(x for x in values if x.is_cuda)
                costs.add('sim_observation_d2h',before,n,devices,transferred)
                before=clock()
            conn.send(result)
            if costs:
                costs.add('ipc_observation_send',before,n,payload=payload_bytes(values))
        obs=env.reset(seed=seed)[0]
        if obs['agent']['qpos'].device!=gpu_device:
            raise RuntimeError(f"Expected ManiSkill qpos on {gpu_device}, got {obs['agent']['qpos'].device}")
        if costs:
            costs.add('sim_startup',start,n,devices)
        send_observation(obs)
        while True:
            op,x=conn.recv()
            if op=='stop':
                break
            if op=='report':
                snapshots=Costs.process_memory({gpu_device:'simulation'},group)
                conn.send((costs.rows if costs else [],snapshots))
                continue
            if costs:
                if op=='step':
                    cycle+=1
                costs.set_position(cycle,group)
                begin=clock()
            x=torch.as_tensor(x,device=env.unwrapped.device)
            if costs:
                costs.add('sim_'+op+'_input_h2d',begin,n,devices,payload_bytes((x,)))
                begin=clock()
            if op=='reset':
                ids=x.nonzero().flatten()
                obs=env.reset(options={'env_idx':ids})[0] if len(ids) else obs
                if costs:
                    costs.add('sim_reset',begin,len(ids),devices)
                send_observation(obs)
            else:
                obs,r,t,tr,info=env.step(x)
                if costs:
                    costs.add('sim_physics_render',begin,n,devices)
                send_observation(obs,r,t,tr,info['success'])
    except Exception:
        conn.send(traceback.format_exc())
    finally:
        if env is not None:
            env.close()
        conn.close()


class Mani:
    def __init__(self,ids,n,seed,costs=None,group=0):
        self.pool=[]
        self.costs=costs
        self.group=group
        self.cycle=-1
        ctx=mp.get_context('spawn')
        try:
            for j,g in enumerate(ids):
                parent,child=ctx.Pipe()
                p=ctx.Process(target=worker,args=(child,g,n//len(ids),seed+j*(n//len(ids)),costs is not None,group))
                p.start()
                child.close()
                self.pool.append((parent,p))
            if costs:
                costs.set_position(-1,group)
            self.initial=self.collect()
            if costs:
                costs.set_position(-1,-1)
        except BaseException:
            self.close()
            raise

    def collect(self):
        results=[]
        for c,p in self.pool:
            if self.costs:
                t0=clock()
            if not c.poll(300):
                raise TimeoutError('simulation timeout')
            if self.costs:
                self.costs.add('ipc_wait',t0,1)
                t0=clock()
            item=c.recv()
            if isinstance(item,str):
                raise RuntimeError(item)
            if self.costs:
                self.costs.add('ipc_recv_unpickle',t0,len(item[0]),payload=sum(x.nbytes for x in item))
            results.append(item)
        if self.costs:
            t0=clock()
            output=tuple(torch.cat([torch.from_numpy(t) for t in field]) for field in zip(*results))
            self.costs.add('ipc_cpu_concat',t0,len(output[0]))
            return output
        return tuple(torch.cat([torch.from_numpy(t) for t in field]) for field in zip(*results))

    def send(self,op,x):
        if self.costs:
            if op=='step':
                self.cycle+=1
            self.costs.set_position(self.cycle,self.group)
        for (conn,_),chunk in zip(self.pool,x.chunk(len(self.pool)),strict=True):
            if self.costs:
                t0=clock()
            conn.send((op,chunk.numpy()))
            if self.costs:
                self.costs.add('ipc_pickle_send',t0,len(chunk),payload=payload_bytes((chunk,)))
        return self.collect()

    def obs(self):
        return self.initial

    def step(self,a):
        q,img,r,t,tr,s=self.send('step',a)
        return (q,img),r,t.bool(),tr.bool(),s.bool()

    def reset(self,mask):
        return self.send('reset',mask)

    def close(self):
        for c,p in self.pool:
            if p.is_alive():
                try:
                    c.send(('stop',None))
                except (BrokenPipeError,EOFError,OSError):
                    pass
            p.join(5)
            if p.is_alive():
                p.terminate()
                p.join()
            c.close()


class Groups:
    """One vector environment per independent group.

    On the server each group owns one ManiSkill process per simulation GPU.
    This isolates reset state, but costs extra GPU contexts and memory. Compare
    serial and pipelined runs with identical groups before attributing a gain.
    """
    def __init__(self, build, count, pipeline):
        self.envs=[]
        self.pool=None
        self.pipeline=pipeline
        try:
            for g in range(count):
                self.envs.append(build(g))
            # One simulation lane, one inference lane. Never dispatch two
            # simulator steps concurrently to the same GPU in a rollout.
            if count>1:
                self.pool=ThreadPoolExecutor(max_workers=1)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)
        for env in self.envs:
            env.close()

    @staticmethod
    @torch.no_grad()
    def simulate(env,actions):
        begin=clock()
        obs,r,t,tr,success=env.step(actions)
        done=t|tr
        # Both backends return owned observations detached from simulator state.
        # Finish any reset in the same simulation lane as the step.
        reset=env.reset(done) if done.any() else None
        return begin,clock(),obs,r,t,tr,success,done,reset

    def advance(self,actions,encode,record):
        """The caller retains the barrier at the end of each vector step."""
        jobs=list(zip(self.envs,actions.chunk(len(self.envs)),strict=True))
        if self.pipeline:
            futures=[self.pool.submit(self.simulate,*job) for job in jobs]
        results=[]
        for g,job in enumerate(jobs):
            if self.pipeline:
                result=futures[g].result()
            elif self.pool:
                # Same process count and thread hops as the pipelined case.
                result=self.pool.submit(self.simulate,*job).result()
            else:
                result=self.simulate(*job)
            begin,end,obs,r,t,tr,success,done,reset=result
            count=int(done.sum())
            record(g,'step',begin,end,len(r),count)
            begin=clock()
            ns=encode(obs)
            record(g,'infer',begin,clock(),len(ns),count)
            following=ns
            if reset is not None:
                begin=clock()
                new_state=encode(reset)
                record(g,'reset_infer',begin,clock(),len(new_state),count)
                # Time limits need the terminal observation for bootstrapping.
                # Only replace the *next rollout input*, never the replay target.
                following=torch.where(done[:,None],new_state,ns)
            results.append((r,ns,t,tr,success,following))
        if len(results)==1:
            return results[0]
        return tuple(torch.cat(field) for field in zip(*results,strict=True))


class Frozen:
    """One independent SmolVLA instance per inference GPU. Replan every step."""
    def __init__(self,devices,path,task,costs=None):
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.factory import make_pre_post_processors
        self.task=task
        self.costs=costs
        self.models=[]
        for device in devices:
            with torch.cuda.device(device):
                if costs:
                    t0=clock()
                m=SmolVLAPolicy.from_pretrained(path).to(device).eval().requires_grad_(False)
                cfg=m.config
                images=list(cfg.image_features)
                if (len(images)!=1 or tuple(cfg.input_features['observation.state'].shape)!=(9,)
                        or tuple(cfg.action_feature.shape)!=(8,) or cfg.n_obs_steps!=1):
                    raise ValueError('Require one RGB view, Panda qpos[9], normalized joint delta[8], n_obs_steps=1')
                pre,post=make_pre_post_processors(cfg,pretrained_path=path,
                    preprocessor_overrides={'device_processor':{'device':str(device)}})
                self.models.append((device,m,pre,post,images[0]))
                if costs:
                    costs.add('vla_startup',t0,1,(device,))
        self.pool=ThreadPoolExecutor(len(devices))
        # Both SmolVLA replicas stay resident throughout a rolling experiment.
        # Only change the active prefix while all inference jobs are complete.
        self.active_count=len(devices)
        self.helper_delay=0.
        self.helper_slept=0.

    def set_helper(self,active):
        if len(self.models)!=2 or self.helper_delay:
            raise RuntimeError('switch requires an idle, dual-replica inference pool')
        self.active_count=2 if active else 1

    @torch.no_grad()
    def part(self,job):
        (device,m,pre,post,key),q,img,position,delay=job
        if self.costs:
            self.costs.set_position(*position)
        with torch.cuda.device(device):
            if delay:
                # Controlled CPU-side delay before helper submission. The other
                # inference worker is free to proceed, so this can be hidden.
                t0=clock()
                sleep(delay)
                self.helper_slept+=clock()-t0
            size=m.config.image_features[key].shape[-2:]
            if self.costs:
                before=clock()
            img=img.to(device)
            if self.costs:
                self.costs.add('vla_rgb_h2d',before,len(q),(device,),payload_bytes((img,)))
                before=clock()
            if img.dtype==torch.uint8:
                img=img.float()/255
            img=F.interpolate(img,size=size,mode='bilinear',align_corners=False)
            if self.costs:
                self.costs.add('vla_resize_normalize',before,len(q),(device,))
                before=clock()
            q=q.to(device)
            if self.costs:
                self.costs.add('vla_qpos_h2d',before,len(q),(device,),payload_bytes((q,)))
                before=clock()
            batch=pre({'observation.state':q,key:img,'task':[self.task]*len(q)})
            m.reset()
            if self.costs:
                self.costs.add('vla_processor_reset',before,len(q),(device,))
                before=clock()
            predicted=m.predict_action_chunk(batch)[:,0]
            if self.costs:
                self.costs.add('vla_forward',before,len(q),(device,))
                before=clock()
            a=post(predicted).float().cpu()
            if self.costs:
                self.costs.add('vla_postprocess_d2h',before,len(q),(device,),payload_bytes((a,)))
            if a.shape!=(len(q),8) or not torch.isfinite(a).all() or a.abs().max()>1.05:
                raise ValueError('Verify action units, processor and controller')
            return a.clamp(-1,1)

    def __call__(self,q,img):
        n=self.active_count
        position=self.costs.position() if self.costs else None
        # Arm once per vector step. Resets and further groups cannot reapply it.
        delay,self.helper_delay=self.helper_delay,0.
        jobs=zip(self.models[:n],q.chunk(n),img.chunk(n),strict=True)
        return torch.cat(list(self.pool.map(self.part,((*job,position,delay if i==1 else 0.)
                                                       for i,job in enumerate(jobs)))))

    def close(self):
        self.pool.shutdown()
