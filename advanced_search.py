"""Layer 3 discrete optimization with a shared, explicit measurement budget.

Only measure(point) may observe the workload. It returns a dict with ok=True,
strictly positive seconds, energy_j, upload_mib, and vram/cpu/link margins.
Every normalized slack is signed so that >= 0 passes. A completed but infeasible
trial still has ok=True. Return ok=False for a failed or incomplete measurement.
See SEARCH.md for the experiment protocol and interpretation of each method.
"""
from collections.abc import Mapping
from itertools import combinations, product
import math
from numbers import Real
import random

METHODS = ('random', 'greedy', 'sa', 'ucb', 'cbo', 'nsga2')
OBJECTIVES = ('seconds', 'energy_j', 'upload_mib')
CONSTRAINTS = ('vram', 'cpu', 'link')
LAYOUTS = ('211', '121', '112')
SCHEDULES = ((1, 0), (2, 0), (2, 1))
ENCODINGS = ('fp32', 'uint8')


def space(algorithm, orders=('0123', '0132')):
    """Return legal points (layout, groups, pipeline, image_transfer, order, H)."""
    if algorithm not in ('ppo', 'sac'):
        raise ValueError('Select ppo or sac explicitly')
    orders = tuple(orders)
    if (not orders or len(set(orders)) != len(orders) or
            any(not isinstance(o, str) or sorted(o) != list('0123') for o in orders)):
        raise ValueError('Supply distinct permutations of the four logical GPU indices')
    limits = (0,) if algorithm == 'ppo' else (8, 16, 32)
    return [(layout, k, pipe, dtype, order, h)
            for layout, (k, pipe), dtype, order, h in
            product(LAYOUTS, SCHEDULES, ENCODINGS, orders, limits)]


def _finite(v):
    try:
        return isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v)
    except OverflowError:
        return False


def _complete(m):
    return (isinstance(m, Mapping) and m.get('ok') is True
            and all(_finite(m.get(k)) and m[k] > 0 for k in OBJECTIVES)
            and isinstance(m.get('margins'), Mapping) and set(CONSTRAINTS) <= m['margins'].keys()
            and all(isinstance(k, str) and k and _finite(v)
                    for k, v in m['margins'].items()))


def _safe_values(value):
    """Keep failed observations serializable without making a gap look like zero."""
    import numpy as np
    if isinstance(value, Mapping):
        return {k: _safe_values(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_values(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, Real):
        return float(value) if math.isfinite(value) else None
    return value


def _violation(m):
    if not _complete(m):
        return math.inf
    return sum(max(0., -float(v)) for v in m['margins'].values())


def feasible(metrics):
    """All objectives must be observed and every registered constraint must pass."""
    return _violation(metrics) == 0.


def _objectives(m):
    return tuple(m[k] for k in OBJECTIVES)


def winner(history):
    """Common deployment rule. Exact ties use energy, payload and then query order."""
    return min((x for x, m in history.items() if feasible(m)),
               key=lambda x: _objectives(history[x]), default=None)


def _dominates(a, b):
    """Deb's constrained dominance. Missing observations always rank last."""
    va, vb = _violation(a), _violation(b)
    if va or vb:
        return va < vb
    return (all(a[k] <= b[k] for k in OBJECTIVES)
            and any(a[k] < b[k] for k in OBJECTIVES))


def pareto(history):
    """Feasible nondominated observations, including distinct points tied on costs."""
    valid = [x for x, m in history.items() if feasible(m)]
    return [x for x in valid if not any(_dominates(history[y], history[x]) for y in valid)]


def _kernel(grid, features):
    # Each factor is a categorical equality kernel or a Gaussian RBF. The
    # hardware vector may only contain pre-search probe measurements or constants.
    import numpy as np
    size = len(grid)
    dist = np.zeros((size, size))
    for j in (0, 3, 4):
        category = np.asarray([x[j] for x in grid])
        dist += category[:, None] != category[None, :]
    for column in ([math.log2(x[1]) for x in grid], [x[2] for x in grid],
                   [math.log2(x[5]) if x[5] else 0. for x in grid]):
        a = np.asarray(column, dtype=float)
        dist += .5 * (a[:, None] - a[None, :])**2
    if features is not None:
        if not isinstance(features, Mapping) or any(x not in features for x in grid):
            raise ValueError('Pre-search features must cover the complete candidate set')
        z = np.asarray([features[x] for x in grid], dtype=float)
        if z.ndim != 2 or not z.shape[1] or not np.isfinite(z).all():
            raise ValueError('Hardware feature vectors must be finite and nonempty')
        z = (z - z.mean(axis=0)) / np.maximum(z.std(axis=0), 1e-12)
        dist += .5 * ((z[:, None, :] - z[None, :, :])**2).mean(axis=2)
    return np.exp(-dist)


def _posterior(kernel, observed, pending, y):
    """Unit prior variance, fixed noise variance .05, one or more responses."""
    import numpy as np
    cross = kernel[np.ix_(observed, pending)]
    weights = np.linalg.solve(kernel[np.ix_(observed, observed)] + .05*np.eye(len(observed)),
                              cross)
    mu = weights.T @ y
    sd = np.sqrt(np.maximum(1e-12, 1. - (weights * cross).sum(axis=0)))
    return mu, sd


def _log_cdf(z):
    import numpy as np
    # erfc avoids cancellation on the negative tail. The floor avoids log(0).
    return np.asarray([math.log(max(1e-12, .5*math.erfc(-v/math.sqrt(2)))) for v in z])


def _propose_gp(history, candidates, index, kernel, constrained):
    import numpy as np
    pending = [index[x] for x in candidates]
    measured = [x for x, m in history.items() if _complete(m)]
    score = np.zeros(len(candidates))
    if measured:
        observed = [index[x] for x in measured]
        # Fixed work makes negative log time equivalent to log throughput up to
        # a constant. Include completed infeasible trials in the regression.
        y = -np.log([float(history[x]['seconds']) for x in measured])
        y = (y - y.mean()) / max(.03, y.std())
        mean, sd = _posterior(kernel, observed, pending, y)
        score = mean + 1.5 * sd
        if constrained:
            names = sorted(history[measured[0]]['margins'])
            margins = np.asarray([[history[x]['margins'][k] for k in names]
                                  for x in measured], dtype=float)
            # Do not subtract the mean. Zero is the physical feasibility boundary.
            margins = np.clip(margins, -1., 1.)
            margins /= np.maximum(.05, np.sqrt((margins**2).mean(axis=0)))
            predicted, uncertainty = _posterior(kernel, observed, pending, margins)
            for column in predicted.T:
                score += _log_cdf(column / uncertainty)
    if constrained:
        # A separate validity score includes failed launches. They have no
        # invented speed, energy, payload or resource slack labels.
        observed = [index[x] for x in history]
        labels = np.asarray([1. if _complete(m) else -1. for m in history.values()])
        mean, sd = _posterior(kernel, observed, pending, labels)
        score += _log_cdf(mean / sd)
    # Candidate order was randomly permuted before evaluating the acquisition.
    return candidates[int(np.argmax(score))]


def _rank_and_crowding(population, history):
    """NSGA-II fast nondominated sort and front-wise crowding distances."""
    losses = dict.fromkeys(population, 0)
    beats = {x: [] for x in population}
    for a, b in combinations(population, 2):
        if _dominates(history[a], history[b]):
            beats[a].append(b)
            losses[b] += 1
        elif _dominates(history[b], history[a]):
            beats[b].append(a)
            losses[a] += 1
    front = [x for x in population if losses[x] == 0]
    rank, distance = {}, dict.fromkeys(population, 0.)
    depth = 0
    while front:
        # Infeasible points at equal violation, including failed trials,
        # remain tied. Only feasible points have a meaningful Pareto front.
        if feasible(history[front[0]]):
            for key in OBJECTIVES:
                ordered = sorted(front, key=lambda x: history[x][key])
                span = history[ordered[-1]][key] - history[ordered[0]][key]
                if span <= 0:
                    continue
                distance[ordered[0]] = distance[ordered[-1]] = math.inf
                for a, x, b in zip(ordered, ordered[1:], ordered[2:]):
                    distance[x] += (history[b][key] - history[a][key]) / span
        following = []
        for x in front:
            rank[x] = depth
            for y in beats[x]:
                losses[y] -= 1
                if losses[y] == 0:
                    following.append(y)
        front = following
        depth += 1
    return {x: (rank[x], -distance[x]) for x in population}


def _genes(x):
    # Keep groups and pipeline together. A single group cannot overlap itself.
    return (x[0], x[1:3], *x[3:])


def _breed(parents, quality, choices, available, rng):
    def tournament():
        left, right = rng.sample(parents, 2)
        return min((left, right), key=quality.__getitem__)

    mutable = [i for i, options in enumerate(choices) if len(options) > 1]
    for _ in range(32):
        a, b = _genes(tournament()), _genes(tournament())
        child = list(a)
        if rng.random() < .9:
            child = [u if rng.random() < .5 else v for u, v in zip(a, b)]
        for i in mutable:
            if rng.random() < 1/len(mutable):
                child[i] = rng.choice([v for v in choices[i] if v != child[i]])
        x = (child[0], *child[1], *child[2:])
        if x in available:
            return x
    # The feasible design grid can have holes after preflight exclusions.
    return rng.choice(available)


def _nsga2(grid, start, budget, query, history, population, rng):
    choices = [list(dict.fromkeys(values)) for values in zip(*map(_genes, grid))]
    parents = [start] + rng.sample([x for x in grid if x != start], min(population, budget)-1)
    for x in parents:
        query(x)
    while len(history) < budget:
        quality = _rank_and_crowding(parents, history)
        children = []
        for _ in range(min(population, budget - len(history))):
            available = [x for x in grid if x not in history]
            child = _breed(parents, quality, choices, available, rng)
            query(child)
            children.append(child)
        # Elitist environmental selection from both generations. Shuffle first
        # to make exact ties reproducible without preferring a grid ordering.
        union = parents + children
        rng.shuffle(union)
        quality = _rank_and_crowding(union, history)
        parents = sorted(union, key=quality.__getitem__)[:population]


def _accept(old, new, method, iteration, uniform):
    old_v, new_v = _violation(old), _violation(new)
    if old_v or new_v:
        return new_v <= old_v
    delta = math.log(old['seconds']) - math.log(new['seconds'])
    return delta >= 0 or (method == 'sa' and uniform < math.exp(delta / (.12*.8**iteration)))


def select(method, grid, start, budget, measure, seed=42, features=None, population=4):
    """Return the complete query history, including failures and rejected proposals.

    features maps each candidate to a vector known before any trial, such as
    predicted copy time from device probes. Only cbo uses these covariates.
    measure must record expected workload failures as {'ok': False}. Unexpected
    exceptions propagate so a driver error cannot masquerade as poor performance.
    """
    if method not in METHODS:
        raise ValueError('Unknown search method')
    grid = list(grid)
    if (not isinstance(budget, int) or not 1 <= budget <= len(grid) or start not in grid
            or len(set(grid)) != len(grid)):
        raise ValueError('Require a unique grid, legal start and attainable query budget')
    if not isinstance(population, int) or population < 2:
        raise ValueError('The evolutionary population must contain at least two points')
    algorithm = 'ppo' if start[5] == 0 else 'sac'
    allowed = set(space(algorithm, tuple(dict.fromkeys(x[4] for x in grid))))
    if any(x not in allowed for x in grid):
        raise ValueError('Illegal schedule or mixed policy semantics')
    index = {x: i for i, x in enumerate(grid)}
    kernel = _kernel(grid, features if method == 'cbo' else None) if method in ('ucb', 'cbo') else None
    rng = random.Random(seed)
    history = {}
    schema = None

    def query(x):
        nonlocal schema
        if x not in index or x in history or len(history) >= budget:
            raise RuntimeError('Invalid or redundant proposal')
        result = measure(x)
        m = _safe_values(result) if isinstance(result, Mapping) else {}
        if not _complete(m):
            m['ok'] = False
        elif schema is None:
            schema = set(m['margins'])
        elif set(m['margins']) != schema:
            m.update(ok=False, reason='constraint_schema_mismatch')
        history[x] = m

    if method == 'nsga2':
        _nsga2(grid, start, budget, query, history, population, rng)
        return history

    current = start
    query(start)
    for i in range(1, budget):
        remaining = [x for x in grid if x not in history]
        rng.shuffle(remaining)
        if method == 'random':
            x = remaining[0]
        elif method in ('greedy', 'sa'):
            x = next((z for z in remaining if sum(a != b for a, b in zip(current, z)) == 1),
                     remaining[0])
        else:
            x = _propose_gp(history, remaining, index, kernel, method == 'cbo')
        query(x)
        if method in ('greedy', 'sa') and _accept(history[current], history[x], method, i, rng.random()):
            current = x
    return history
