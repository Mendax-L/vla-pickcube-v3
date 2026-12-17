"""One reproducible wall-clock window for the VLA-RESULTS/1 text exchange.

Keep the original event IDs and full-precision millisecond timestamps.  A
dictionary of repeated lane/phase names keeps PPO minibatch traces small.
No timings or flow edges are inferred by the TXT decoder.
"""
import math
from pathlib import Path
import re

from schedule_plot import clean
from trace_adapter import from_run


def _window(events):
    # These labels are the public event names in trace_adapter.from_run.
    cycles = sorted({e['cycle'] for e in events
                     if e['label'] in ('物理与渲染', '仿真与通信')
                     and e['cycle'] != '' and e['cycle'] >= 0})
    if not cycles:
        raise ValueError('No identifiable acquisition cycle')
    ends = {e['cycle'] for e in events if e['module'] == 'PPO 轨迹'
            and e['label'] == '优势与回报'}
    # An even number of complete rounds gives the boundary just before
    # the second half begins. A single round retains its only update.
    choices = [c for c in cycles if c in ends] or cycles
    cycle = choices[(len(choices)-1)//2]
    spans = [e for e in events if e['cycle'] == cycle
             and e['label'] != '出队含等待'
             and e['module'] not in ('SAC 训练', '回放池')
             and e['label'] != '策略快照']
    # In SAC a consumer can lag behind the collector. Its work is included
    # below by actual overlap, regardless of the batch number it processed.
    return cycle, min(e['start_ms'] for e in spans), max(e['end_ms'] for e in spans)


def _id(text):
    if not re.fullmatch(r'e[1-9][0-9]*', text):
        raise ValueError('Unexpected trace event ID')
    return int(text[1:])


def pack_trace(folder: Path) -> dict:
    events, flows = from_run(Path(folder))
    cycle, lo, hi = _window(events)
    lanes, rows, edges, ids = {}, [], [], set()
    for e in events:
        if e['end_ms'] <= lo or e['start_ms'] >= hi:
            continue
        ids.add(e['id'])
        key = (e['device'], e['module'], e['label'], e['kind'])
        lane = lanes.setdefault(key, len(lanes))
        rows.append([_id(e['id']), lane, e['start_ms'], e['end_ms'],
                     e['cycle'], e['group'], e['version'], e['bytes']])
    for f in flows:
        if f['source'] in ids and f['target'] in ids:
            edges.append([_id(f['source']), _id(f['target']), f['label'], f['bytes'], f['kind']])
    block = dict(cycle=cycle, lo=lo, hi=hi, lanes=[list(k) for k in lanes],
                 events=rows, flows=edges)
    unpack_trace(block)  # check before advertising a usable window
    return block


def _text(s):
    if not isinstance(s, str) or not re.fullmatch(r'[\w .:+\-]{1,100}', s):
        raise ValueError('Unexpected trace label')
    return s


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def unpack_trace(block: dict):
    """Return the original typed rows; clean() normalizes some IDs to strings."""
    cycle, lo, hi = block['cycle'], block['lo'], block['hi']
    if (type(cycle) is not int or cycle < 0 or not _number(lo) or not _number(hi)
            or hi <= lo or not 1 <= len(block['events']) <= 1800):
        raise ValueError('Invalid trace window or SVG event limit exceeded')
    lanes = block['lanes']
    events, flows = [], []
    for i, lane, start, end, c, group, version, size in block['events']:
        if (type(i) is not int or i < 1 or type(lane) is not int or not 0 <= lane < len(lanes)
                or not _number(start) or not _number(end) or start >= hi or end <= lo
                or any(v != '' and type(v) is not int for v in (c, group, version))
                or type(size) is not int):
            raise ValueError('Invalid event in trace window')
        device, module, label, kind = map(_text, lanes[lane])
        events.append(dict(id=f'e{i}', device=device, module=module, start_ms=start,
                           end_ms=end, label=label, cycle=c, group=group, version=version,
                           bytes=size, kind=kind))
    for a, b, label, size, kind in block['flows']:
        if any(type(v) is not int for v in (a, b, size)):
            raise ValueError('Invalid trace flow')
        flows.append(dict(source=f'e{a}', target=f'e{b}', label=_text(label),
                          bytes=size, kind=_text(kind)))
    clean(events, flows)
    if not any(e['cycle'] == cycle and e['label'] in ('物理与渲染', '仿真与通信') for e in events):
        raise ValueError('Missing acquisition anchor')
    return events, flows
