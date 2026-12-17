"""Off-policy 四卡规划器 + 在线更新配额。只依赖 Python 3.9+ 标准库。"""
from fractions import Fraction
import argparse
import csv
import math
import random


class Budget:
    """由单个协调器串行调用。一个更新指一次完整全局 learner 迭代。"""
    def __init__(self, warmup=1024, utd="1/4", burst=8):
        self.utd = Fraction(str(utd))
        if self.utd <= 0 or warmup < 0 or burst < 1:
            raise ValueError("invalid limits")
        self.warmup, self.burst = warmup, burst
        self.added = self.done = 0

    def insert(self, committed):
        # 只统计成功提交的新在线 transition。离线演示和重复采样均不计。
        if not isinstance(committed, int) or committed < 0:
            raise ValueError("invalid insert count")
        self.added += committed

    @property
    def pending(self):
        return int(max(0, self.added-self.warmup)*self.utd)-self.done

    def permit(self, ready, actor_lag, max_lag):
        # ready 由回放池根据有效样本数、episode 边界等条件给出。
        if not ready or actor_lag > max_lag:
            return 0
        return min(self.burst, self.pending)

    def complete(self, count=1):
        # 只在成功完成全局更新后记账，多卡 DDP 不得每张卡重复计数。
        if not isinstance(count,int) or not 0 <= count <= self.pending:
            raise ValueError("invalid completed updates")
        self.done += count

    def pause_producer(self, limit):
        # 训练明显跟不上时在安全边界暂停派发新 rollout。
        return self.pending >= limit


def predict(row, utd, batch):
    """各项转成等效 transition/s。输入为同一部署下各阶段可持续容量。"""
    if sum(int(row[k]) for k in ('sim','infer','learn')) != 4:
        raise ValueError('expected four GPUs')
    if any(int(row[k]) < 1 for k in ('sim','infer','learn')):
        raise ValueError('only dedicated placement is supported')
    caps = dict(sim=float(row['env_s']), infer=float(row['action_s']),
                write=float(row['insert_s']), replay=float(row['sample_s'])/(batch*utd),
                learn=float(row['update_s'])/utd)
    if any(not math.isfinite(x) or x<=0 for x in caps.values()):
        raise ValueError('invalid rate')
    slow = min(caps, key=caps.get)
    return caps[slow], slow


def anneal(scores, seed=42, proposals=30):
    # 小候选集可直接穷举。退火作教学对照，保留历史最优。
    rng = random.Random(seed)
    cur = best = 0
    for k in range(proposals):
        other = rng.randrange(len(scores))
        delta = math.log(scores[other]/scores[cur])
        if delta >= 0 or rng.random() < math.exp(delta/(.15*.9**k)):
            cur = other
        if scores[cur] > scores[best]:
            best = cur
    return best


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('csv')
    parser.add_argument('--utd', default='1/4')
    parser.add_argument('--batch', type=int, default=64)
    args = parser.parse_args()
    utd = float(Fraction(args.utd))
    if not 0 < utd < math.inf or args.batch < 1:
        parser.error('UTD and batch must be positive')
    with open(args.csv, encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        parser.error('no candidates')
    scores = []
    for row in rows:
        rate, slow = predict(row,utd,args.batch)
        scores.append(rate)
        print(f"{row['name']}: {rate:.2f} transitions/s, {rate*utd:.2f} updates/s, bottleneck={slow}")
    best = max(range(len(scores)), key=scores.__getitem__)
    sa = anneal(scores)
    print('exhaustive:',rows[best]['name'],'SA:',rows[sa]['name'])
    print('Capacity estimates only. Validate with end-to-end runs.')
