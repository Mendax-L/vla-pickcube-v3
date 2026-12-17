"""Server-only CUDA transfer probe. Run on the four assigned, idle GPUs.

python probe_links.py runs/hardware

Each measurement is wall time for a complete copy (or list of copies) and an
endpoint fence. This is neither a DMA-only timer nor a test of NVLink routing.
No distributed job, CPU affinity change or device reconfiguration is required.
"""
import argparse
import csv
import ctypes
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import threading
from time import perf_counter_ns
import uuid

import torch


def smi(*args):
    """Keep failures, including 'Not Supported', distinct from negative results."""
    try:
        p = subprocess.run(['nvidia-smi', *args], capture_output=True,
                           text=True, timeout=8, check=False)
        return {'args': list(args), 'code': p.returncode,
                'out': p.stdout.strip(), 'err': p.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'args': list(args), 'code': None, 'out': '', 'err': str(exc)}


def query(id_, fields):
    record = smi('-i', id_, '--query-gpu='+','.join(fields),
                 '--format=csv,noheader,nounits')
    rows = list(csv.reader(record['out'].splitlines(), skipinitialspace=True))
    if record['code'] == 0 and len(rows) == 1 and len(rows[0]) == len(fields):
        return dict(zip(fields, rows[0]))
    return {'error': record}


def cuda_identifier(device):
    """Never assume CUDA ordinal equals nvidia-smi index under CUDA_VISIBLE_DEVICES."""
    prop = torch.cuda.get_device_properties(device)
    raw = str(getattr(prop, 'uuid', ''))
    if raw.startswith('MIG-') or 'MIG ' in prop.name:
        raise RuntimeError('This protocol requires four full GPUs, not MIG slices.')
    try:
        return 'GPU-'+str(uuid.UUID(raw.removeprefix('GPU-')))
    except ValueError:
        # Linux CUDA driver ordinals use the same visibility mask as this process.
        lib = ctypes.CDLL('libcuda.so.1')
        handle = ctypes.c_int()
        bus = ctypes.create_string_buffer(32)
        if (lib.cuInit(0) or lib.cuDeviceGet(ctypes.byref(handle), device)
                or lib.cuDeviceGetPCIBusId(bus, len(bus), handle)):
            raise RuntimeError(f'Cannot map cuda:{device} to a physical device')
        return bus.value.decode('ascii')


def pci_path(bus):
    domain, slot, func = bus.lower().split(':')
    return Path('/sys/bus/pci/devices') / f'{int(domain,16):04x}:{slot}:{func}'


def sysfs(path):
    result = {}
    for key in ('numa_node', 'local_cpulist', 'current_link_speed',
                'current_link_width', 'max_link_speed', 'max_link_width'):
        try:
            result[key] = (path/key).read_text().strip()
        except OSError:
            result[key] = None
    return result


def link_state(id_, path):
    return {'sysfs': sysfs(path), 'nvidia_smi': query(id_, (
        'pcie.link.gen.current', 'pcie.link.width.current',
        'pcie.link.gen.max', 'pcie.link.width.max'))}


def describe(device):
    id_ = cuda_identifier(device)
    hw = query(id_, ('index', 'uuid', 'pci.bus_id', 'driver_version'))
    if 'error' in hw:
        raise RuntimeError(f'Cannot resolve CUDA hardware identifier {id_}: {hw}')
    dev_uuid = hw['uuid']
    if not dev_uuid.startswith('GPU-'):
        raise RuntimeError(f'Unexpected UUID {dev_uuid}')
    bus = hw['pci.bus_id']
    props = torch.cuda.get_device_properties(device)
    with torch.cuda.device(device):
        free, total = torch.cuda.mem_get_info()
    return dict(logical=device, name=props.name, uuid=dev_uuid,
                nvidia_smi_index=int(hw['index']), pci_bus_id=bus,
                driver_version=hw['driver_version'], sm_count=props.multi_processor_count,
                compute_capability=list(torch.cuda.get_device_capability(device)),
                memory_total_bytes=total, memory_free_bytes=free,
                idle=link_state(dev_uuid, pci_path(bus)),
                nvlink_status=smi('nvlink', '-s', '-i', dev_uuid),
                nvlink_capabilities=smi('nvlink', '-c', '-i', dev_uuid))


def topology_matrix(devices, *args):
    """Keep just the GPU rows/columns assigned to this job, in CUDA logical order."""
    record = smi('topo', *args)
    if record['code'] != 0:
        return record
    selected = [f"GPU{d['nvidia_smi_index']}" for d in devices]
    lines = [s.split() for s in record['out'].splitlines() if s.strip()]
    try:
        header = next(line for line in lines if set(selected).issubset(line))
        cols = [header.index(label) + 1 for label in selected]
        matrix = [[next(line for line in lines if line[0] == label and line is not header)[col]
                   for col in cols] for label in selected]
        return dict(args=record['args'], code=0, labels=selected, matrix=matrix)
    except (StopIteration, IndexError, ValueError, RuntimeError):
        return dict(args=record['args'], code=0, labels=selected, matrix=None,
                    err='Could not parse topology table. Check nvidia-smi topo manually.')


def loaded_link(device):
    """Sample during an independent pinned H2D burst, outside all timed trials."""
    i = device['logical']
    host = torch.ones(8*1024*1024, dtype=torch.uint8, pin_memory=True)
    dst = torch.empty_like(host, device=f'cuda:{i}')
    ready, stop = threading.Event(), threading.Event()
    errors = []

    def copy_loop():
        try:
            with torch.cuda.device(i):
                while not stop.is_set():
                    for _ in range(8):
                        dst.copy_(host, non_blocking=True)
                    torch.cuda.synchronize(i)
                    ready.set()
        except Exception as exc:
            errors.append(str(exc))
            ready.set()

    t = threading.Thread(target=copy_loop, daemon=True)
    t.start()
    try:
        if not ready.wait(10) or errors:
            return {'error': errors or ['H2D burst did not start']}
        result = link_state(device['uuid'], pci_path(device['pci_bus_id']))
    finally:
        stop.set()
        t.join()
    return {'error': errors} if errors else result


def payloads(mib):
    # The learner sends s, z, r, next_s and terminated in separate .to() calls.
    # truncated and version stay on the host. The packed case is a comparator.
    replay = [(torch.float32, (64,d)) for d in (65,8,1,65)] + [(torch.bool, (64,1))]
    return {
        'rgb_uint8_E16': [(torch.uint8, (16,128,128,3))],
        'rgb_fp32_E16': [(torch.float32, (16,3,128,128))],
        'qpos_E16': [(torch.float32, (16,9))],
        'actions_E16': [(torch.float32, (16,8))],
        'replay_B64_5copies': replay,
        'replay_B64_packed': [(torch.uint8, (35648,))],
        'bulk': [(torch.uint8, (mib*1024*1024,))]}


def measure(src, dst, pinned, spec, warmup, repeats):
    endpoints = [i for i in (src,dst) if i is not None]
    with torch.cuda.device(endpoints[0]):
        def allocate(device, fill):
            kw = (dict(device='cpu', pin_memory=pinned) if device is None
                  else dict(device=f'cuda:{device}'))
            return [torch.full(shape, fill, dtype=dtype, **kw) for dtype,shape in spec]

        a, b = allocate(src, 1), allocate(dst, 0)
        pairs = list(zip(b,a))
        def sync():
            for i in endpoints:
                torch.cuda.synchronize(i)

        sync()
        samples = []
        for j in range(warmup+repeats):
            t0 = perf_counter_ns()
            for target, source in pairs:
                target.copy_(source, non_blocking=True)
            sync()
            elapsed = (perf_counter_ns()-t0)/1000
            if j>=warmup:
                samples.append(elapsed)
        if not all(t.flatten()[0].item()==1 and t.flatten()[-1].item()==1 for t in b):
            raise RuntimeError('Destination edge-value check failed')
        return statistics.median(samples), sorted(samples)[math.ceil(.95*repeats)-1]


def routes():
    for i in range(4):
        for kind in ('pageable', 'pinned'):
            yield 'H2D', None, i, kind
            yield 'D2H', i, None, kind
        for j in range(4):
            if i!=j:
                yield 'D2D', i, j, 'n/a'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--warmup',type=int,default=5)
    parser.add_argument('--repeats',type=int,default=25)
    parser.add_argument('--bulk-mib',type=int,default=64)
    args=parser.parse_args()
    if args.warmup<1 or args.repeats<3 or not 1<=args.bulk_mib<=256:
        parser.error('Use warmup >= 1, repeats >= 3, and 1..256 MiB')
    if torch.cuda.device_count()!=4:
        parser.error('Expose exactly the four assigned CUDA GPUs')
    args.out.mkdir(parents=True,exist_ok=False)
    devices=[describe(i) for i in range(4)]
    if len({d['pci_bus_id'] for d in devices})!=4:
        raise RuntimeError('Four distinct physical GPU addresses required')
    access=[[torch.cuda.can_device_access_peer(i,j) if i!=j else None
             for j in range(4)] for i in range(4)]
    topo=dict(utc=datetime.now(timezone.utc).isoformat(),torch_version=str(torch.__version__),
              cuda_version=torch.version.cuda,devices=devices,peer_access=access,
              cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
              topo_m=topology_matrix(devices,'-m'),p2p_nvlink=topology_matrix(devices,'-p2p','n'),
              p2p_pcie=topology_matrix(devices,'-p2p','p'),
              warmup=args.warmup,repeats=args.repeats,bulk_mib=args.bulk_mib,
              timing='Synchronous wall time including torch copy dispatch and endpoint synchronization. '
                     'Successful D2D does not identify a direct path. Matrices use CUDA logical order.')
    for device in devices:
        try:
            device['h2d_load']=loaded_link(device)
        except Exception as exc:
            device['h2d_load']={'error':str(exc)}
    (args.out/'topology.json').write_text(json.dumps(topo,indent=2))
    names='direction src dst host_memory payload copies bytes can_access_peer median_us p95_us GB_s status'.split()
    failed=0
    with (args.out/'transfers.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=names)
        w.writeheader()
        for direction,src,dst,kind in routes():
            for payload,spec in payloads(args.bulk_mib).items():
                n=sum(math.prod(shape)*torch.empty((),dtype=dtype).element_size() for dtype,shape in spec)
                row=dict(direction=direction,src='cpu' if src is None else src,
                         dst='cpu' if dst is None else dst,host_memory=kind,payload=payload,
                         copies=len(spec),bytes=n,can_access_peer=access[src][dst] if direction=='D2D' else '')
                try:
                    med,tail=measure(src,dst,kind=='pinned',spec,args.warmup,args.repeats)
                    row.update(median_us=med,p95_us=tail,GB_s=n/(med*1000),status='ok')
                except Exception as exc:
                    row.update(status=str(exc).replace('\n',' ')[:512])
                    failed+=1
                w.writerow(row)
                f.flush()
    print('Assigned GPU UUIDs in logical order:', ','.join(x['uuid'] for x in devices))
    if failed:
        raise SystemExit(f'{failed} transfer measurements failed. Review status column.')


if __name__=='__main__':
    main()
