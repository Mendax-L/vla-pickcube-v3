"""Create an offline, shareable hardware dashboard. Uses no CUDA or web server."""
from argparse import ArgumentParser
from base64 import b64encode
from pathlib import Path
import json
from dashboard_data import collect, STAGES, _json, _rows, _label, _number

TEMPLATE = Path(__file__).with_name('hardware.html')
MARKER = '<script id="measurements" type="application/json">{}</script>'


def hardware(root):
    folder = root/'hardware'
    if folder.is_symlink():
        return {}
    topo = _json(folder/'topology.json')
    info = {'cards': [], 'transfers': [], 'peer': topo.get('peer_access') or []}
    for name in ('topo_m','p2p_pcie','p2p_nvlink'):
        info[name] = (topo.get(name) or {}).get('matrix') or []
    for row in topo.get('devices',[]):
        card = {k:row.get(k) for k in ('logical','uuid','name','pci_bus_id','nvidia_smi_index')}
        card['numa'] = row.get('idle',{}).get('sysfs',{}).get('numa_node')
        for state in ('idle','h2d_load'):
            link = row.get(state,{})
            smi, sysfs = link.get('nvidia_smi',{}), link.get('sysfs',{})
            gen, width = (smi.get('pcie.link.'+key+'.current') for key in ('gen','width'))
            if _number(gen) and _number(width):
                card[state] = f'Gen{gen} ×{width}'
            elif sysfs.get('current_link_speed') and sysfs.get('current_link_width'):
                card[state] = f"{sysfs['current_link_speed']} ×{sysfs['current_link_width']}"
            else:
                card[state] = None
        info['cards'].append(card)
    for row in _rows(folder/'transfers.csv'):
        transfer = {k:_label(row.get(k)) for k in ('direction','src','dst','host_memory','payload')}
        for k in ('bytes','median_us','p95_us','GB_s'):
            transfer[k] = _number(row.get(k)) if row.get('status')=='ok' else None
        info['transfers'].append(transfer)
    return info


def add_traces(root, data):
    # A hidden backlogged learner can make a fast producer look attractive.
    for run in data['runs']:
        tag = run['summary']['tag']
        trace = list(_rows(root/run['stage']/tag/'trace.csv'))
        if len(trace)>250:
            trace = [trace[round(i*(len(trace)-1)/249)] for i in range(250)]
        run['progress']=[dict(t=_number(r.get('seconds')),pending=_number(r.get('pending')),
                             age=_number(r.get('mean_sample_version_age'))) for r in trace]


def collect_pairs(root):
    # rates-* includes tuner aliases when methods selected the same configuration.
    groups = {}
    for stage in STAGES:
        folder = root/stage
        if folder.is_symlink() or stage in ('diagnostic','ppo_diagnostic'):
            continue
        protocol = _json(folder/'protocol.json')
        if protocol.get('mode')!='vla' or protocol.get('diagnose'):
            continue
        if protocol.get('steps')!=8192:
            continue
        if stage.startswith('ppo_'):
            if (protocol.get('algorithm')!='ppo' or protocol.get('rollout_size')!=512
                    or protocol.get('epochs')!=4 or protocol.get('envs')!=16):
                continue
        elif stage!='rollout' and (protocol.get('warmup')!=1024 or protocol.get('algorithm','sac')!='sac'):
            continue
        rates = {}
        for f in sorted(folder.glob('rates-*.json')):
            seed = f.stem[6:]
            if not seed.isdigit():
                continue
            for key,value in _json(f).items():
                if _label(key) and _number(value) and _number(value)>0:
                    rates.setdefault(key,{})[seed]=_number(value)
        if rates:
            groups[stage]=rates
    for tag in ('','ppo_'):
        names=(tag+'cpu_small',tag+'cpu_full')
        if not all(n in groups for n in names):
            continue
        small, full = (_json(root/n/'protocol.json') for n in names)
        if all(small.get(k)==full.get(k) for k in ('layout','envs','limit','image_transfer',
                'algorithm','rollout_size','epochs','gpu_order','checkpoint','stage','steps','warmup','no_host_monitor')):
            groups[tag+'cpu_pair']={prefix+'-'+arm:rates for prefix in names for arm,rates in groups[prefix].items()}
    return groups


def preflight_checks(root):
    folder=root/'preflight'
    checks=[]
    if not folder.is_symlink():
        for trial in sorted(folder.glob('*')):
            if trial.is_symlink() or not trial.is_dir():
                continue
            row=_json(trial/'headroom.json')
            if not row or not isinstance(row.get('point'),list):
                continue
            checks.append(dict(tag=_label(trial.name),point=row['point'],algorithm=_label(row.get('algorithm')),
                               matched_point=row.get('matched_point'),pipeline=row.get('pipeline'),
                               gpu_order=_label(row.get('gpu_order')),image_transfer=_label(row.get('image_transfer')),
                               status=_label(row.get('status')),
                               reserve=_number(row.get('minimum_free_mib')),
                               cards=[{k:c.get(k) for k in ('uuid','min_free_mib','samples','app_samples','max_gap_s')}
                                      for c in row.get('cards',[])]))
    return checks


def render(root):
    root=Path(root)
    payload=collect(root)
    for run in payload['runs']:
        if not run['costs']:
            continue
        from schedule_plot import from_experiment, preview
        folder=root/run['stage']/run['summary']['tag']
        try:
            svg=preview(folder,*from_experiment(folder))
            run['schedule_svg']=b64encode(svg.encode('utf-8')).decode('ascii')
        except (ValueError,KeyError,OSError) as exc:
            print('Check timeline:',folder,exc)
    add_traces(root,payload)
    payload.update(hardware=hardware(root),pairs=collect_pairs(root))
    payload['preflight']=preflight_checks(root)
    return render_payload(payload)


def render_payload(payload):
    """Use the same template when restoring a compact, offline TXT export."""
    serialized=json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    serialized=serialized.replace('<',r'\u003c').replace('>',r'\u003e').replace('&',r'\u0026')
    template=TEMPLATE.read_text(encoding='utf-8')
    if template.count(MARKER)!=1:
        raise ValueError('Check hardware.html data placeholder')
    return template.replace(MARKER,MARKER.replace('{}',serialized))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path,help='experiment folder, e.g. runs')
    args=parser.parse_args()
    if not args.root.is_dir():
        parser.error('experiment folder does not exist')
    out=args.root/'dashboard.html'
    if out.is_symlink():
        parser.error('refusing to overwrite a symlink')
    out.write_text(render(args.root),encoding='utf-8')
    print(out)
