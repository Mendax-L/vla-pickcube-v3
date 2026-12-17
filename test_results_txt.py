"""File-format fixtures only. No training, robot, CUDA, network or ML library."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

from results_txt import comparisons, export, gather, load, rebuild, serialize
from txt_eval import _wilson
from txt_traces import unpack_trace


def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj),encoding='utf-8')


def write_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


CKPT='/home/private/account/frozen'
UUID='GPU-11111111-1111-2222-3333-44444444444'
START='2026-01-01T00:00:00+00:00'
END='2026-01-01T00:00:04+00:00'


def fixture(root,name='closed'):
    d=root/name
    ppo=name.startswith('ppo_')
    diag=name.endswith('diagnostic')
    kind='io' if diag else 'tune' if name.endswith('tune') else 'closed'
    warm=None if ppo else 128 if diag else 1024
    n=512 if diag else 8192
    alg='ppo' if ppo else 'sac'
    common=dict(algorithm=alg,image_transfer='fp32',gpu_order='0123',envs=16,
                mode='vla',layout='121',diagnose=diag,limit=None if ppo else 16)
    if ppo:
        common.update(rollout_size=512,epochs=4)
    count=1 if diag else 2
    proto=dict(stage=kind,checkpoint=CKPT,steps=n,repeats=count,warmup=warm,**common)
    arms=['121-split','121-pipe']
    if diag:
        arms=['121-fp32-0123']
    if kind=='tune':
        arms=['fixed','sa']
    selected={k:['121',2,16,common['limit'],i==1] for i,k in enumerate(arms)}
    if kind=='tune':
        selected['greedy']=selected['sa']
    write_json(d/'protocol.json',proto)
    write_json(d/'selected.json',selected)
    write_json(d/'comparison.json',{})
    measurements=[]
    for seed in range(101,101+count):
        rates={}
        for i,arm in enumerate(arms):
            tag=f'{arm}-{seed}'
            f=d/tag
            seconds=4 if i==0 else 2 if seed==101 else 5
            updates=n//16 if ppo else (n-warm)//4
            rates[arm]=n/seconds
            cfg=dict(seed=seed,groups=2,pipeline=i==1,**common)
            stat=dict(algorithm=alg,updates=updates,transitions=n,seconds=seconds)
            write_json(f/'config.json',dict(steps=n,checkpoint=CKPT,batch=64,warmup=warm,utd='1/4',**cfg))
            write_json(f/'summary.json',stat)
            measurements.append(dict(tag=tag,process_s=seconds+2,app_start_utc=START,app_end_utc=END,
                                     **{**cfg,**stat}))
            if ppo:
                write_csv(f/'rounds.csv',[dict(round=j+1,behavior_version=j,published_version=j+1,updates=32,
                          total_updates=(j+1)*32,transitions=512,total_transitions=(j+1)*512) for j in range(n//512)])
            else:
                write_csv(f/'trace.csv',[dict(inserted=n,updates=updates,seconds=seconds,pending=0,sample_s=.03)])
            write_csv(f/'timeline.csv',[dict(stage='step',cycle=31,group=0,start_s=.01,end_s=.02,version=0)])
            write_csv(f/'host_process.csv',[dict(timestamp_utc=START,cpu_core_pct=185)])
            write_json(f/'memory.json',{'process_devices':[dict(pid=999991,device='cuda:0',group=0,role='sim',peak_reserved_bytes=124)]})
            if diag:
                phases=[('sim_physics_render','cuda:0',15),('sim_physics_render','cuda:0',31),
                        ('sim_observation_d2h','cuda:0',31),('ppo_gae','cpu',31),
                        ('ppo_forward_backward_step','cuda:3',31),('ppo_snapshot_d2h','cuda:3',31),
                        ('ppo_install_cpu','cpu',31)]
                write_csv(f/'costs.csv',[dict(phase=p,device=g,cycle=c,group=-1 if j>2 else 0,
                          start_s=j/100,end_s=(j+1)/100,payload_bytes=128,elapsed_ms=10,items=1)
                          for j,(p,g,c) in enumerate(phases)])
        if kind=='tune':
            rates['greedy']=rates['sa']
        write_json(d/f'rates-{seed}.json',rates)
    write_csv(d/'measurements.csv',measurements)
    write_csv(d/'gpu.csv',[dict(timestamp_utc=START,gpu_uuid=UUID+str(i),memory_used_mib=12,
              memory_total_mib=100,utilization_pct=10,power_w=20) for i in range(4)])


def evaluation(root,tag='base',actor=None,split='test',changed=False):
    d=root/split/tag
    seeds=list(range(2_000_000,2_000_100)) if split=='test' else list(range(1_000_000,1_000_020))
    write_json(d/'config.json',dict(checkpoint=CKPT,actor=actor,seeds=seeds,split='test' if split=='test' else 'validation'))
    rows=[dict(seed=s,initial_sha256=sha256(str(s+int(changed)).encode()).hexdigest(),
               success=s%2,steps=4,reward=.5,terminated=1,truncated=0,hit_horizon=0) for s in seeds]
    write_csv(d/'episodes.csv',rows)
    n=len(rows)
    write_json(d/'summary.json',dict(episodes=n,successes=n//2,success_rate=.5,mean_steps=4,mean_reward=.5,
                                    wilson_95=_wilson(n//2,n)))


class ReturnFile(unittest.TestCase):
    def setUp(self):
        box=TemporaryDirectory()
        self.addCleanup(box.cleanup)
        self.root=Path(box.name)/'runs'
        self.root.mkdir()
        self.path=self.root.parent/'results.txt'

    def test_round_trip_and_rebuild(self):
        fixture(self.root)
        fixture(self.root,'ppo_diagnostic')
        evaluation(self.root)
        evaluation(self.root,'step-100',split='val')
        write_json(self.root/'manifest.json',dict(change_notes=['增加采样','/tmp/forbidden'],password='private'))
        write_json(self.root/'hardware/topology.json',dict(devices=[dict(logical=i,name='GPU',uuid=UUID+str(i))
                                                                   for i in range(4)]))
        a=export(self.root,self.path)
        raw=self.path.read_text()
        self.assertEqual(raw,serialize(gather(self.root)))
        self.assertNotIn('/home/',raw)
        self.assertNotIn('forbidden',raw)
        self.assertNotIn(UUID,raw)
        self.assertNotIn('999991',raw)
        self.assertIn('g0',raw)
        self.assertEqual(a['info']['status'],'REVIEW')
        self.assertEqual(a['invalid'],[])
        self.assertEqual(a['info']['diagnostic_windows'],1)
        self.assertNotIn('ppo_diagnostic',a['pairs'])
        self.assertEqual(len(a['evaluations']),2)
        self.assertTrue(all(r['valid'] for r in a['evaluations']))
        c,=comparisons(a)
        self.assertEqual(c['n'],2)
        self.assertAlmostEqual(c['mean_gain_pct'],40)
        self.assertAlmostEqual(c['mean_time_saved_pct'],12.5)
        block=next(d['TRACE'] for d in a['details'].values() if 'TRACE' in d)
        self.assertEqual(block['cycle'],31)
        events,flows=unpack_trace(block)
        self.assertTrue(flows)
        self.assertTrue(any(e['module']=='PPO 训练' for e in events))
        out=rebuild(a,self.path.parent/'recovered')
        self.assertIn('TXT 摘要',(out/'dashboard.html').read_text())
        self.assertIn('40.00%',(out/'report-results.md').read_text())
        figures=list(out.rglob('*.svg'))
        self.assertEqual(len(figures),3)
        for chart in figures:
            ElementTree.parse(chart)
        with self.assertRaises(FileExistsError):
            rebuild(a,out)
        with self.assertRaises(FileExistsError):
            export(self.root,self.path)
        export(self.root,self.path,force=True)
        self.assertEqual(raw,self.path.read_text())

    def test_reused_candidate_and_corrupted_trial(self):
        fixture(self.root,'tune')
        d=self.root/'tune'/'sa-102'
        write_csv(d/'trace.csv',[dict(inserted=8192,pending=5)])
        data=export(self.root,self.path)
        self.assertEqual(len(data['invalid']),1)
        self.assertEqual(data['pairs']['tune']['sa'],data['pairs']['tune']['greedy'])
        self.assertEqual([x['n'] for x in comparisons(data)],[1,1])
        self.assertTrue(any('debt' in s for s in data['notes']))

    def test_distinct_branch_and_cpu_pairs(self):
        for name in ('ppo_closed','cpu_small','cpu_full'):
            fixture(self.root,name)
        data=export(self.root,self.path)
        self.assertEqual(data['invalid'],[])
        self.assertEqual(len([p for p in comparisons(data) if p['stage']=='cpu_pair']),2)
        self.assertIn('ppo_closed',data['pairs'])

    def test_config_mismatch_and_eval_mismatch(self):
        fixture(self.root)
        evaluation(self.root)
        evaluation(self.root,'actor','runs/closed/121-pipe-101/actor.pt',changed=True)
        f=self.root/'closed/121-pipe-102/config.json'
        write_json(f,dict(json.loads(f.read_text()),gpu_order='1023'))
        data=export(self.root,self.path)
        self.assertEqual(len(data['invalid']),1)
        self.assertEqual(comparisons(data)[0]['n'],1)
        self.assertFalse(any(e['valid'] for e in data['evaluations']))

    def test_registered_exclusion_and_wrong_alias(self):
        fixture(self.root)
        write_json(self.root/'manifest.json',{'excluded_runs':['closed/121-pipe-101']})
        data=export(self.root,self.path)
        c,=comparisons(data)
        self.assertEqual(c['seeds'],'102')
        self.assertIsNone(c['sd_gain_pct'])
        data['pairs']['closed']['121-pipe']=data['pairs']['closed']['121-split']
        self.path.write_text(serialize(data))
        with self.assertRaises(ValueError):
            load(self.path)

    def test_ppo_version_debt(self):
        fixture(self.root,'ppo_closed')
        path=self.root/'ppo_closed/121-split-101/rounds.csv'
        with path.open() as f:
            rows=list(csv.DictReader(f))
        rows[5]['published_version']='42'
        write_csv(path,rows)
        data=export(self.root,self.path)
        self.assertTrue(any('PPO rounds' in n for n in data['notes']))
        self.assertEqual(comparisons(data)[0]['seeds'],'102')

    def test_failure_only_and_damage(self):
        with self.assertRaises(ValueError):
            export(self.root,self.path)
        write_json(self.root/'manifest.json',dict(failures=['smoke OOM']))
        export(self.root,self.path)
        raw=self.path.read_text()
        self.path.write_bytes(raw.replace('\n','\r\n').encode())
        self.assertIn('smoke OOM',load(self.path)['meta']['failures'])
        for broken in (raw[:-30],raw.replace('OOM','XXX'),raw.replace('VLA-RESULTS/2','VLA-RESULTS/3')):
            self.path.write_text(broken)
            with self.assertRaises(ValueError):
                load(self.path)
        with self.assertRaises(ValueError):
            export(self.root,self.path,force=True)


if __name__=='__main__':
    unittest.main()
