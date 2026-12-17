"""Compact, path-free evaluation records for results.txt. No ML dependencies."""
import csv
from hashlib import sha256
import math
from pathlib import Path
import re
from statistics import mean

from dashboard_data import STAGES, _json
from opt_contract import STAGE


_SEEDS = {'val': list(range(1_000_000, 1_000_020)),
          'test': list(range(2_000_000, 2_000_100))}
_TAG = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.+-]{0,127}')


def _safe_tag(tag):
    return (_TAG.fullmatch(tag) and
            not re.search(r'(?:(?<![a-z0-9])(?:hf_|sk-)|GPU-[a-f0-9]{8}-|secret|password|token)', tag, re.I))


def _source(config):
    """Parse the actor label only. Never open a path from a run's config."""
    if 'actor' in config and config['actor'] is None:
        return 'base'
    actor = config.get('actor')
    if isinstance(actor, str):
        parts = actor.replace('\\', '/').split('/')
        if (len(parts) >= 3 and parts[-1] == 'actor.pt' and (parts[-3] in STAGES or STAGE.fullmatch(parts[-3]))
                and _safe_tag(parts[-2])):
            return '/'.join(parts[-3:-1])
    return ''


def _wilson(wins, n):
    z = 1.959963984540054
    center = (wins + z*z/2) / (n + z*z)
    half = z * math.sqrt(wins*(1-wins/n) + z*z/4) / (n + z*z)
    return max(0., center-half), min(1., center+half)


def _read_episodes(path, issues):
    rows = []
    if not path.is_symlink() and path.is_file():
        try:
            with path.open(encoding='utf-8-sig', newline='') as f:
                for row in csv.DictReader(f, strict=True):
                    seed = int(row['seed'])
                    initial = row['initial_sha256'].lower()
                    win, steps, reward = int(row['success']), int(row['steps']), float(row['reward'])
                    if (not re.fullmatch('[a-f0-9]{64}', initial) or win not in (0, 1)
                            or not 1 <= steps <= 50 or not math.isfinite(reward)):
                        raise ValueError
                    done = [int(row[key]) for key in ('terminated', 'truncated', 'hit_horizon')]
                    if (any(x not in (0, 1) for x in done) or done[-1] != int(steps == 50)
                            or not (win or any(done))):
                        issues.append('invalid episode ending')
                    rows.append((seed, initial, win, steps, reward))
        except (OSError, csv.Error, TypeError, ValueError, KeyError, AttributeError):
            issues.append('invalid episodes')
    if not rows:
        issues.append('missing or empty episodes')
    return sorted(rows)


def _one(folder, split, tag):
    config, summary = (_json(folder/name) for name in ('config.json', 'summary.json'))
    source = _source(config)
    issues = []
    expected = _SEEDS[split]
    if config.get('split') != ('validation' if split == 'val' else 'test') or config.get('seeds') != expected:
        issues.append('config split or seeds')
    if not source or split == 'val' and source != 'base':
        issues.append('unknown or incompatible actor')
    if config.get('env', 'PickCube-v1') != 'PickCube-v1' or config.get('scale', .25) != .25:
        issues.append('environment or residual scale')
    rows = _read_episodes(folder/'episodes.csv', issues)
    seeds = [r[0] for r in rows]
    if seeds != expected:
        issues.append('missing, duplicate or unexpected seeds')
    bits = ''.join(str(r[2]) for r in rows)
    wins, n = bits.count('1'), len(rows)
    rate = wins/n if n else None
    lo, hi = _wilson(wins, n) if n else (None, None)
    steps = mean(r[3] for r in rows) if n else None
    reward = mean(r[4] for r in rows) if n else None
    try:
        if (not n or summary['episodes'] != n or summary['successes'] != wins
                or not math.isclose(summary['success_rate'], rate, abs_tol=1e-8)
                or not math.isclose(summary['mean_steps'], steps, abs_tol=1e-8)
                or not math.isclose(summary['mean_reward'], reward, abs_tol=1e-8)
                or not all(math.isclose(x, y, abs_tol=1e-8)
                           for x, y in zip(summary['wilson_95'], (lo, hi), strict=True))):
            issues.append('summary mismatch')
    except (KeyError, TypeError, ValueError):
        issues.append('missing or malformed summary')
    # Seed order is implicit in the split. Compare initial states independently
    # of the training seed and policy without sending every initial image hash.
    seed_hash = sha256(''.join(f'{s}\n' for s in seeds).encode()).hexdigest()
    initial = sha256(''.join(f'{r[0]}:{r[1]}\n' for r in rows).encode()).hexdigest()
    result = dict(split=split, tag=tag, source=source, n=n, wins=wins, rate=rate,
                  lo=lo, hi=hi, steps_mean=steps, reward_mean=reward, seed_hash=seed_hash,
                  initial_hash=initial, success_bits=bits, valid=not issues)
    return result, sorted(set(issues))


def collect_evals(root: Path, warnings: list[str]) -> list[dict]:
    """Keep incomplete trials for auditing, but flag them as ineligible."""
    results = []
    for split in _SEEDS:
        parent = Path(root)/split
        if parent.is_symlink() or not parent.is_dir():
            continue
        current = []
        for folder in sorted(parent.iterdir()):
            if folder.is_symlink() or not folder.is_dir():
                continue
            if not _safe_tag(folder.name):
                warnings.append(split+' unsafe evaluation label omitted')
                continue
            row, issues = _one(folder, split, folder.name)
            if issues:
                warnings.append(f'{split}/{folder.name} '+', '.join(issues))
            current.append(row)
        eligible = [r for r in current if r['valid']]
        if split == 'test' and eligible and not any(r['source'] == 'base' for r in eligible):
            warnings.append('test missing frozen base evaluation')
        if len({r['initial_hash'] for r in eligible}) > 1:
            warnings.append(split+' initial observation hash mismatch across policies')
            for row in eligible:
                row['valid'] = False
        results.extend(current)
    return results
