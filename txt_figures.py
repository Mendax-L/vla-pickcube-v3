"""Two deterministic, standalone vector figures for the compact server return."""
from collections import defaultdict
from html import escape
import math
from pathlib import Path

INK, SUB, RULE = '#18354a', '#536b7a', '#d6e2e6'
TEAL, RUST, BLUE = '#00776a', '#b54d24', '#3568ae'


def _chart(rows, gain):
    groups = defaultdict(list)
    for r in rows:
        key = r['stage'] if gain else r['source'].split('/')[0]
        groups[key].append(r)
    if gain:
        title = '调度方案的配对吞吐增益'
        note = '逐种子计算相对基线的吞吐变化，再取均值。横线表示均值上下各一个样本标准差，单对种子只画均值。'
        extent = max(abs(r['mean_gain_pct']) + (r['sd_gain_pct'] or 0) for r in rows)
        unit = 10 ** math.floor(math.log10(max(extent, .01) / 2))
        step = max(1, math.ceil(extent / (2 * unit))) * unit
        ticks = [i * step for i in range(-2, 3)]
    else:
        title = 'PickCube 独立测试成功率'
        note = '圆点表示成功率，横线表示 Wilson 95% 置信区间。每行对应一次策略测试，共用场景的多次测试分别列出。'
        ticks = [0, 25, 50, 75, 100]
    height = 104 + 36 * len(groups) + 50 * len(rows)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}" '
           f'viewBox="0 0 1200 {height}" role="img" aria-labelledby="title desc">',
           f'<title id="title">{title}</title><desc id="desc">{note}</desc>',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="Arial, PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif" '
           'style="font-variant-numeric:tabular-nums">']

    def text(x, y, value, size=14, color=INK, anchor='start', weight=400):
        svg.append(f'<text x="{x:.2f}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{weight}" fill="{color}">{escape(value)}</text>')

    def line(x, y, end, bottom, color=RULE, width=1):
        svg.append(f'<path d="M{x:.2f} {y}L{end:.2f} {bottom}" stroke="{color}" stroke-width="{width}"/>')

    def at(v):
        return 340 + 530 * (v - ticks[0]) / (ticks[-1] - ticks[0])

    def short(label):
        return label if len(label) <= 30 else label[:17] + '…' + label[-12:]

    line(28, 23, 28, 46, TEAL, 5)
    text(43, 44, title, 25, weight=700)
    text(28, 74, note, 15, SUB)
    y = 88
    for stage in sorted(groups, key=lambda s: (s not in ('base', 'rollout'), s)):
        these = groups[stage]
        branch = {'base': '冻结策略', 'rollout': '纯采集'}.get(stage, 'PPO' if 'ppo' in stage.split('_') else 'SAC')
        svg.append(f'<rect x="20" y="{y}" width="1160" height="36" fill="#f0f5f5"/>')
        text(32, y+23, f'{branch}  ·  {stage}', 15, weight=700)
        text(982, y+23, '配对种子数' if gain else '成功 / 总回合', 14, SUB, 'end')
        text(1164, y+23, '平均增益' if gain else '成功率', 14, SUB, 'end')
        for t in ticks:
            text(at(t), y+23, f'{t:g}%', 14, SUB, 'middle')
            line(at(t), y+36, at(t), y+36+50*len(these), SUB if gain and t == 0 else RULE)
        y += 36
        for r in sorted(these, key=lambda d: (d['reference'], d['candidate']) if gain else (d['source'], d['tag'])):
            if gain:
                name, secondary = r['candidate'], '基线  ' + short(r['reference'])
                v, sd = r['mean_gain_pct'], r['sd_gain_pct']
                lo, hi = v - (sd or 0), v + (sd or 0)
                count, value = str(r['n']), f'{v:+.2f}%'
                color = TEAL if v > 0 else RUST if v < 0 else SUB
                hint = f"{name} / {r['reference']}" + (f' · SD {sd:.2f} 个百分点' if sd is not None else '')
            else:
                name, secondary = r['tag'], short(r['source'])
                v, lo, hi = (100*r[k] for k in ('rate', 'lo', 'hi'))
                count, value, color = f"{r['wins']} / {r['n']}", f'{v:.1f}%', BLUE
                hint = f"{name} / {r['source']} · Wilson 95% [{lo:.2f}%, {hi:.2f}%]"
            svg.append(f'<g><title>{escape(hint)}</title>')
            text(32, y+20, short(name), 15, weight=600)
            text(32, y+39, secondary, 13, SUB)
            text(982, y+31, count, 15, SUB, 'end')
            text(1164, y+31, value, 17, color, 'end', 700)
            if hi > lo:
                line(at(lo), y+25, at(hi), y+25, color, 2)
                for bound in (lo, hi):
                    line(at(bound), y+20, at(bound), y+30, color, 2)
            svg.append(f'<circle cx="{at(v):.2f}" cy="{y+25}" r="5.5" fill="{color}" stroke="white"/></g>')
            y += 50
            line(20, y, 1180, y)
    return '\n'.join([*svg, '</g></svg>', ''])


def write_figures(dest: Path, comparisons: list[dict], evaluations: list[dict]) -> list[str]:
    """Omit figures without eligible records. Preserve one row per comparison or test."""
    gains = [r for r in comparisons if r['n'] and r['mean_gain_pct'] is not None]
    tests = [r for r in evaluations if r['split'] == 'test' and r['valid'] is True and r['n']]
    written = []
    for name, rows, gain in [('throughput.svg', gains, True), ('success.svg', tests, False)]:
        if rows:
            (dest / name).write_text(_chart(rows, gain), encoding='utf-8')
            written.append(name)
    return written
