"""Server-only data preparation. Use 'extract' before ManiSkill RGB replay and 'convert' after."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

SHA = 'b2d4afb30fa309755862b98c342e6ee18918253c93f3bbac16ed6670748f26d8'
STEM = 'trajectory.none.pd_joint_delta_pos.physx_cuda'
RAW = Path('data/raw')
ZIP = Path('data/PickCube-v1.zip')
OUT = Path('data/lerobot')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def source():
    check(hashlib.sha256(ZIP.read_bytes()).hexdigest() == SHA, 'Unexpected archive SHA256')
    with ZipFile(ZIP) as z:
        files = {ext:z.read('PickCube-v1/rl/'+STEM+ext) for ext in ('.json','.h5')}
    metadata = json.loads(files['.json'])
    eps = metadata['episodes']
    check(len(eps)==997 and len({e['episode_seed'] for e in eps})==997, 'Expected 997 unique episodes')
    check(all(e['success'] and e['control_mode']=='pd_joint_delta_pos' for e in eps),'Unexpected source')
    def rank(e):
        return hashlib.sha256(('pickcube-v1:'+str(e['episode_seed'])).encode()).hexdigest()
    return files, sorted(eps,key=rank)


def extract():
    files,_ = source()
    RAW.mkdir(parents=True,exist_ok=True)
    for ext,content in files.items():
        path = RAW/(STEM+ext)
        if not path.exists():
            path.write_bytes(content)
        check(path.read_bytes()==content, f'File conflict: {path}')
    print(RAW/(STEM+'.h5'))


def convert(path):
    import h5py
    import numpy as np
    from convert import write
    files,eps=source()
    raw=RAW/(STEM+'.h5')
    check(raw.read_bytes()==files['.h5'],'Wrong source H5')
    info=json.loads(path.with_suffix('.json').read_text())
    cfg=info['env_info']['env_kwargs']
    check(info['env_info']['env_id']=='PickCube-v1' and cfg.get('robot_uids','panda')=='panda'
          and cfg['control_mode']=='pd_joint_delta_pos' and cfg['obs_mode']=='rgb','Wrong replay environment')
    mapping={e['episode_seed']:e for e in info['episodes']}
    check(len(info['episodes'])==len(mapping)==len(eps) and set(mapping)=={e['episode_seed'] for e in eps},
          'Replay must preserve exactly 997 source seeds. Check missing or duplicate episodes.')
    check(len({e['episode_id'] for e in mapping.values()})==997,'Duplicate replay ID')
    rows=[]
    with h5py.File(path,'r') as data,h5py.File(raw,'r') as src:
        for i,e in enumerate(eps):
            rec=mapping[e['episode_seed']]
            key='traj_'+str(rec['episode_id'])
            old='traj_'+str(e['episode_id'])
            n=e['elapsed_steps']
            tr=data[key]
            act=tr['actions'][:]
            rgb=tr['obs/sensor_data/base_camera/rgb']
            q=tr['obs/agent/qpos'][:]
            check(rec.get('success') and rec['elapsed_steps']==n and act.shape==(n,8), 'Replay unsuccessful or shortened: '+key)
            check(q.shape==(n+1,9) and rgb.shape==(n+1,128,128,3) and rgb.dtype==np.uint8,'Wrong observation: '+key)
            check(np.isfinite(q).all() and np.isfinite(act).all() and np.abs(act).max()<=1.001,'Invalid values: '+key)
            check(np.allclose(act,src[old]['actions'][:],rtol=0,atol=1e-5),'Action mismatch: '+old)
            rows.append(dict(split='train' if i<897 else 'val',index=i if i<897 else i-897,
                             episode_seed=e['episode_seed'],source_key=old,replay_key=key,steps=n))
        OUT.mkdir(parents=True,exist_ok=False)
        for split in ['train','val']:
            keys=[r['replay_key'] for r in rows if r['split']==split]
            write(data,OUT/split,20,len(keys),episode_keys=keys,repo_id='local/pickcube_'+split)
    with (OUT/'split.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['extract','convert'])
    p.add_argument('--replayed',type=Path,default=RAW/'trajectory.rgb.pd_joint_delta_pos.physx_cuda.h5')
    args=p.parse_args()
    if args.command=='extract':
        extract()
    else:
        convert(args.replayed)
