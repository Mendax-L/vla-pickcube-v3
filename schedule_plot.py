"""Stable swimlane SVG. Only the Python standard library is required.

Inputs are wall-clock intervals, not inferred GPU occupancy. All timestamps share
one origin. Flow endpoint IDs are explicit. No adjacency-based edge guessing.
"""
import argparse
from collections import defaultdict
import csv
from html import escape
import math
from pathlib import Path
import re
import unicodedata

PALETTE = {
    'sim':('#127D75','仿真与渲染'), 'infer':('#3469AF','策略推理'),
    'transfer':('#B85A1F','数据搬运'), 'cpu':('#4A6278','主机计算'),
    'replay':('#7958A7','经验处理'), 'learn':('#AC3957','参数更新'),
    'sync':('#846226','策略发布'), 'wait':('#71828C','等待')}
INK='#142F46'
MUTED='#4D6476'
FONT='Noto Sans CJK SC,Source Han Sans SC,PingFang SC,Microsoft YaHei,Arial,sans-serif'
REQUIRED={'id','device','module','start_ms','end_ms'}


def read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def value(v):
    return '' if v is None else str(v).strip()


def literal(v):
    return escape(value(v),quote=True)


def width(text):
    return sum(1 if unicodedata.east_asian_width(c) in ('F','W') else .59 for c in text)


def fit(text,n):
    s=value(text)
    if width(s)<=n:
        return s
    while s and width(s)>n-1:
        s=s[:-1]
    return s+'…' if s else ''


def amount(b):
    for k,unit in [(2**30,'GiB'),(2**20,'MiB'),(1024,'KiB')]:
        if b>=k:
            return f'{b/k:.2f}'.rstrip('0').rstrip('.')+' '+unit
    return f'{b} B' if b else ''


def clean(events,flows):
    by_id={}
    for i,row in enumerate(events,2):
        if not REQUIRED.issubset(row):
            raise ValueError('required event columns: '+','.join(sorted(REQUIRED)))
        e={k:value(v) for k,v in row.items()}
        if not all(e[k] for k in REQUIRED) or e['id'] in by_id:
            raise ValueError(f'events row {i}: missing field or duplicate id')
        e['start_ms'],e['end_ms']=float(e['start_ms']),float(e['end_ms'])
        e['kind']=e.get('kind') or 'cpu'
        e['label']=e.get('label') or e['module']
        e['bytes']=int(e.get('bytes') or 0)
        if (not math.isfinite(e['start_ms']) or not math.isfinite(e['end_ms']) or
                e['end_ms']<=e['start_ms'] or e['kind'] not in PALETTE or e['bytes']<0):
            raise ValueError(f'events row {i}: invalid time, byte count or category')
        by_id[e['id']]=e
    if not by_id:
        raise ValueError('No event rows')
    edges=[]
    for i,row in enumerate(flows,2):
        f={k:value(v) for k,v in row.items()}
        a,b=by_id.get(f.get('source')),by_id.get(f.get('target'))
        if not a or not b or a['end_ms']>b['start_ms']+1e-6:
            raise ValueError(f'flows row {i}: unknown id or source finishes after target starts')
        f['kind']=f.get('kind') or 'data'
        f['bytes']=int(f.get('bytes') or 0)
        f['label']=f.get('label') or ('数据交接' if f['kind']=='data' else '执行依赖')
        if f['bytes']<0 or f['kind'] not in ('data','dependency'):
            raise ValueError(f'flows row {i}: invalid edge kind or bytes')
        edges.append(f)
    events=sorted(by_id.values(),key=lambda x:(x['start_ms'],x['end_ms'],x['id']))
    edges.sort(key=lambda f:(by_id[f['source']]['end_ms'],f['source'],f['target'],f['label']))
    return events,edges


def lane_key(device):
    d=device.lower()
    if d in ('cpu','host') or d.startswith('cpu '):
        return (0,0,d)
    match=re.match(r'(?:gpu|cuda)\s*:?\s*(\d+)',d)
    return (1,int(match[1]),d) if match else (2,0,d)


def ticks(lo,hi,n):
    desired=(hi-lo)/n
    size=10**math.floor(math.log10(desired))
    step=next(k*size for k in (1,2,2.5,5,10) if k*size>=desired)
    digits=max(0,-math.floor(math.log10(step))+1)
    for j in range(math.ceil(lo/step-1e-9),math.floor(hi/step+1e-9)+1):
        yield j*step,f'{j*step:.{digits}f}'.rstrip('0').rstrip('.') if digits else f'{j*step:.0f}'


def draw(events,flows,*,title='训练任务的设备时间线',note='输入事件区间',start=None,end=None,
         pixels=1640,flow_mode='all',compact=False):
    events,flows=clean(events,flows)
    lo=min(e['start_ms'] for e in events) if start is None else float(start)
    hi=max(e['end_ms'] for e in events) if end is None else float(end)
    if not math.isfinite(lo) or not math.isfinite(hi) or hi<=lo or not 1050<=pixels<=6400:
        raise ValueError('Use a positive time window and width 1050..6400')
    shown=[e for e in events if e['end_ms']>lo and e['start_ms']<hi]
    if not shown:
        raise ValueError('No data in this time window')
    visible={e['id']:e for e in shown}
    by_lane=defaultdict(list)
    # Keep other lanes in the comparison, even if idle inside this window.
    for e in (shown if compact else events):
        by_lane[e['device'],e['module']]
    for e in shown:
        by_lane[e['device'],e['module']].append(e)
    priority=('仿真','物理','渲染','观测','预处理','图像','推理输入','SmolVLA','推理',
              '动作','采样','回放','训练','更新','策略','发布')
    def rank(k):
        order=next((i for i,name in enumerate(priority) if k[1].startswith(name)),len(priority))
        return lane_key(k[0]),order,k[1]
    lanes=sorted(by_lane,key=rank)
    left=280
    right=pixels-160
    top=146
    bottom=top
    X=lambda t:left+(right-left)*(t-lo)/(hi-lo)
    layout={}
    spans={}
    for device,module in lanes:
        ends=[]
        for e in by_lane[device,module]:
            track=next((i for i,t in enumerate(ends) if t<=e['start_ms']),len(ends))
            if track==len(ends):
                ends.append(0)
            ends[track]=e['end_ms']
            e['y']=bottom+27+track*38
        h=54+38*max(0,len(ends)-1)
        layout[device,module]=(bottom,h)
        spans[device]=(spans.get(device,(bottom,0))[0],bottom+h)
        bottom+=h
    if len(shown)>1800:
        raise ValueError('More than 1800 events. Zoom with --start-ms/--end-ms or --cycles.')
    edges=[f for f in flows if f['source'] in visible and f['target'] in visible and
           (flow_mode=='all' or flow_mode==f['kind'])]
    labels={}
    for f in edges:
        key=(f['label'],f['bytes'],f['kind'])
        if key not in labels:
            labels[key]=len(labels)+1
        f['number']=labels[key]
    cols=max(2,(pixels-64)//360)
    height=bottom+104+(math.ceil(len(labels)/cols)*29 if labels else 0)
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{pixels}" height="{height}" viewBox="0 0 {pixels} {height}" role="img">',
         '<title>'+literal(title)+'</title>',
         '<desc>'+literal(note)+'</desc>',
         '<defs><marker id="arrow" viewBox="0 0 9 8" markerWidth="8" markerHeight="7" refX="8" refY="4" orient="auto-start-reverse"><path d="M0,0 L9,4 L0,8 Z" fill="#243F54"/></marker></defs>',
         f'<rect width="{pixels}" height="{height}" fill="white"/>',
         f'<g font-family="{FONT}" fill="{INK}" style="font-variant-numeric:tabular-nums">']
    emit=out.append
    def text(x,y,s,sz=15,color=INK,anchor='start',weight=400):
        emit(f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" font-size="{sz}" font-weight="{weight}" text-anchor="{anchor}">{literal(s)}</text>')
    def line(x,y,x2,y2,color='#DCE6EB',w=1,dash=''):
        emit(f'<path d="M{x:.2f} {y:.2f} L{x2:.2f} {y2:.2f}" stroke="{color}" stroke-width="{w}" fill="none" {dash}/>')
    def rect(x,y,w,h,fill,r=0):
        emit(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.4f}" height="{h:.2f}" fill="{fill}" rx="{r:.2f}"/>')
    rect(0,0,pixels,5,'#127D75')
    text(30,45,fit(title,(pixels-365)/26),26,INK,weight=700)
    text(pixels-32,43,f'{lo:,.3f} – {hi:,.3f} ms',16,MUTED,'end',600)
    text(31,76,fit(note,(pixels-90)/15),15,MUTED)
    rect(24,96,pixels-48,50,'#ECF2F5',5)
    text(40,126,'设备',15,MUTED,weight=600)
    text(138,126,'模块',15,MUTED,weight=600)
    text(pixels-35,126,'区间合计 / ms',14,MUTED,'end',600)
    for i,(dev,(y1,y2)) in enumerate(spans.items()):
        rect(24,y1,pixels-48,y2-y1,'#F7FAFB' if i%2==0 else '#FFFFFF')
        rect(24,y1,101,y2-y1,'#E6F1EF' if i%2==0 else '#EAF0F7')
        text(74,(y1+y2)/2+5,fit(dev,6.5),14,INK,'middle',650)
        line(24,y1,pixels-24,y1,'#C9D9E2')
    for (d,m),(y,h) in layout.items():
        line(125,y,pixels-24,y)
        emit('<g><title>'+literal(d+' / '+m)+'</title>')
        text(138,y+h/2+5,fit(m,8.8),15)
        cursor=lo
        total=0.
        for e in by_lane[d,m]:
            a,b=max(cursor,e['start_ms']),min(hi,e['end_ms'])
            total+=max(0,b-a)
            cursor=max(cursor,b)
        total_label=('<0.01' if 0<total<.01 else f'{total:,.2f}') if by_lane[d,m] else '—'
        text(pixels-35,y+h/2+5,total_label,15,MUTED,'end',600)
        emit('</g>')
    for t,label in ticks(lo,hi,(right-left)/104):
        x=X(t)
        line(x,top,x,bottom,'#D6E1E8',1,'stroke-dasharray="3 4"')
        text(x,126,label,14,MUTED,'middle',550)
    line(left,top,left,bottom,'#BCD0DA')
    line(right,top,right,bottom,'#BCD0DA')
    line(24,bottom,pixels-24,bottom)
    # Draw connectors first. Bars obscure crossings, never the actual endpoints.
    badges=[]
    for f in edges:
        a,b=visible[f['source']],visible[f['target']]
        x1,x2=X(a['end_ms']),X(b['start_ms'])
        y1,y2=a['y'],b['y']
        if y1==y2:
            y1-=14
            y2-=14
            route=f'M{x1:.2f} {y1} Q{(x1+x2)/2:.2f} {y1-21} {x2:.2f} {y2}'
            bx,by=(x1+x2)/2,y1-9
        else:
            sign=1 if y2>y1 else -1
            y1+=sign*14
            y2-=sign*15
            dy=(y2-y1)*.45
            route=f'M{x1:.2f} {y1} C{x1:.2f} {y1+dy:.2f} {x2:.2f} {y2-dy:.2f} {x2:.2f} {y2}'
            bx,by=(x1+x2)/2,(y1+y2)/2
            if abs(y1-y2)>50:
                bx,by=x1,y1+sign*12
        dashed='stroke-dasharray="4 3"' if f['kind']=='dependency' else ''
        tooltip=literal(f["source"]+' → '+f["target"]+' · '+f['label']+' '+amount(f['bytes']))
        emit(f'<path d="{route}" fill="none" stroke="#243F54" stroke-width="1.65" marker-end="url(#arrow)" {dashed}><title>{tooltip}</title></path>')
        if len(edges)<=60:
            for dx in (15,-15,31,-31):
                if left<bx+dx<right and all(abs(bx+dx-u)>21 or abs(by-v)>18 for u,v,_ in badges):
                    badges.append((bx+dx,by,f['number']))
                    break
    for e in shown:
        a,b=e['start_ms'],e['end_ms']
        x1,x2=X(max(lo,a)),X(min(hi,b))
        w=x2-x1
        y=e['y']
        color=PALETTE[e['kind']][0]
        suffix=''.join(' · '+k+' '+e[key] for key,k in [('cycle','周期'),('group','组'),('version','版本')] if e.get(key))
        hint=f'{e["id"]} · {e["device"]} / {e["module"]} · {e["label"]} · {a:.6f} – {b:.6f} ms · {b-a:.6f} ms {amount(e["bytes"])}{suffix}'
        emit('<g><title>'+literal(hint)+'</title>')
        if w<.75:
            line((x1+x2)/2,y-14,(x1+x2)/2,y+14,color,.75)
        else:
            rect(x1,y-14,w,28,color,min(4,w/4))
        duration=f'{b-a:.2f}'.rstrip('0').rstrip('.')+' ms'
        label=e['label']
        if a>=lo and b<=hi and w>14*width(label+' · '+duration)+20:
            label+=' · '+duration
        label=fit(label,(w-9)/14)
        if label and w>=22:
            text((x1+x2)/2,y+5,label,14,'white','middle',600)
        emit('</g>')
    for x,y,i in badges:
        emit(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="9" fill="#fff" stroke="#243F54"/>')
        text(x,y+3.9,i,11,INK,'middle',700)
    y=bottom+29
    kinds=[k for k in PALETTE if any(e['kind']==k for e in shown)]
    for i,k in enumerate(kinds):
        x=34+i*(pixels-58)/len(kinds)
        rect(x,y-11,15,13,PALETTE[k][0],2)
        text(x+23,y,PALETTE[k][1],14,INK,weight=550)
    for (label,n,kind),i in labels.items():
        x=35+((i-1)%cols)*(pixels-64)/cols
        yy=y+34+((i-1)//cols)*29
        text(x,yy,str(i).zfill(2),13,'#116C62',weight=700)
        desc=label+(' · '+amount(n) if n else '')+('（依赖）' if kind=='dependency' else '')
        text(x+27,yy,fit(desc,21),14,MUTED)
    text(33,height-22,'横轴为相对时间（ms）   /   实线为数据交接，虚线为执行依赖。箭头长度不表示传输耗时，极短事件以细线标记。',13,MUTED)
    text(pixels-33,height-22,f'{len(shown)} 个事件 · {len(edges)} 条连接',13,MUTED,'end')
    emit('</g></svg>')
    return '\n'.join(out)+'\n'


def cycle_window(events,first,last):
    times=[(float(e['start_ms']),float(e['end_ms'])) for e in events
           if value(e.get('cycle')) not in ('','None') and first<=int(e['cycle'])<=last]
    if not times:
        raise ValueError(f'No events in cycles {first}..{last}')
    return min(a for a,_ in times),max(b for _,b in times)


def from_experiment(folder):
    from trace_adapter import from_run
    return from_run(Path(folder))


def preview(folder,events,flows):
    """Zoom to the central two acquisition cycles, including simultaneous work."""
    cycles=sorted({int(e['cycle']) for e in events if value(e.get('cycle')) and int(e['cycle'])>=0})
    begin=end=None
    if cycles:
        j=max(0,len(cycles)//2-1)
        begin,end=cycle_window(events,cycles[j],cycles[min(j+1,len(cycles)-1)])
    return draw(events,flows,start=begin,end=end,compact=True,
                title='设备与模块时间线  /  '+folder.name,
                note='同步诊断 · 中部采集周期与并发事件，设备标签指关联设备，主机时长包含等待。',
                flow_mode='data')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--events',type=Path,help='event CSV, one row per measured interval')
    source.add_argument('--run',type=Path,help='one study trial folder, not a stage folder')
    p.add_argument('--flows',type=Path,help='explicit edges CSV for --events')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--title')
    p.add_argument('--note')
    p.add_argument('--cycles',type=int,nargs=2,metavar=('FIRST','LAST'))
    p.add_argument('--start-ms',type=float)
    p.add_argument('--end-ms',type=float)
    p.add_argument('--width',type=int,default=1640)
    p.add_argument('--flow-mode',choices=['data','all','none'],default='all')
    p.add_argument('--compact',action='store_true',help='hide lanes with no events in window')
    a=p.parse_args()
    if a.run and a.flows:
        p.error('use --flows together with --events')
    if a.cycles and (a.start_ms is not None or a.end_ms is not None):
        p.error('choose --cycles or a millisecond window')
    if a.out.suffix.lower()!='.svg':
        p.error('output must end in .svg')
    try:
        if a.run:
            events,flows=from_experiment(a.run)
            title=a.title or '设备与模块时间线  /  '+a.run.name
            note=('同步诊断 · 主机计时含等待，设备为关联对象。区间不代表 GPU 内核独占。'
                  if (a.run/'costs.csv').is_file() else '主机阶段记录 · 无分卡诊断，未推断设备活动。')
        else:
            events=read(a.events)
            flows=read(a.flows) if a.flows else []
            title=a.title or '设备与模块时间线'
            note='来自输入表 · 统一时钟下的事件区间。空白表示没有记录到对应事件。'
        if a.cycles:
            a.start_ms,a.end_ms=cycle_window(events,*a.cycles)
        svg=draw(events,flows,title=title,note=a.note or note,start=a.start_ms,end=a.end_ms,
                 pixels=a.width,flow_mode=a.flow_mode,compact=a.compact)
    except (ValueError,KeyError,OSError,csv.Error) as exc:
        p.error(str(exc))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(svg,encoding='utf-8')
    print(a.out)


if __name__=='__main__':
    main()
