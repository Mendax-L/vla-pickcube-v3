"""Convert replayed ManiSkill Panda PickCube RGB trajectories for LeRobot SFT."""
from pathlib import Path
import argparse
import json
import numpy as np

CAM='observation.images.camera1'
STATE='observation.state'
TASK='Pick up the cube and move it to the goal.'


def write(data,root,fps,limit,*,episode_keys=None,repo_id='local/pickcube'):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds=None
    keys=(list(episode_keys) if episode_keys is not None else
          sorted((k for k in data if k.startswith('traj_')),key=lambda x:int(x.split('_')[-1])))
    if not keys:
        raise ValueError('no trajectories')
    for key in keys[:limit]:
        tr=data[key]
        q=np.asarray(tr['obs/agent/qpos'],np.float32)
        rgb=tr['obs/sensor_data/base_camera/rgb']
        act=np.asarray(tr['actions'],np.float32)
        n=len(act)
        if not (q.shape==(n+1,9) and act.shape==(n,8) and len(rgb)==n+1
                and rgb.shape[-1]==3 and rgb.dtype==np.uint8 and np.isfinite(q).all()
                and np.isfinite(act).all() and np.abs(act).max()<=1.001):
            raise ValueError('expected T+1 RGB and Panda qpos, T normalized joint-delta actions')
        if ds is None:
            ds=LeRobotDataset.create(repo_id=repo_id,root=root,robot_type='panda',
                fps=fps,use_videos=False,features={
                    CAM:dict(dtype='image',shape=tuple(rgb.shape[1:]),names=['height','width','channels']),
                    STATE:dict(dtype='float32',shape=(9,),names=['q'+str(j) for j in range(9)]),
                    'action':dict(dtype='float32',shape=(8,),names=['a'+str(j) for j in range(8)])})
        for i in range(n):
            ds.add_frame({CAM:rgb[i],STATE:q[i],'action':act[i],'task':TASK})
        ds.save_episode()
    ds.finalize()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('h5',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--fps',type=int,required=True)
    p.add_argument('--limit',type=int,default=100)
    args=p.parse_args()
    import h5py
    meta=json.loads(args.h5.with_suffix('.json').read_text())
    info=meta['env_info']
    kw=info['env_kwargs']
    if (info['env_id']!='PickCube-v1' or kw.get('robot_uids','panda')!='panda'
           or kw.get('control_mode')!='pd_joint_delta_pos'):
        p.error('verify replayed metadata and use Panda PickCube pd_joint_delta_pos')
    if min(args.fps,args.limit)<1 or args.out.exists():
        p.error('require fresh output path, positive fps and limit')
    with h5py.File(args.h5,'r') as data:
        write(data,args.out,args.fps,args.limit)
