"""Algorithms specialized for the debate model.

Each algorithm returns an ordering (list of agent indices) similar to other
algorithms in the repo. The ordering can be used to produce (f,g) curves
by evaluating prefixes.
"""
from typing import List, Iterable, Optional, Callable
import numpy as np
from itertools import combinations

from debate_model import group_correct_fraction, debate_cost, g_marginal


def ratio_marginal(n: int, answers: np.ndarray, rounds: int = 1, alpha: float = 1.0, beta: float = 1.0, threshold_frac: float = 0.5, adopt_thresholds: Optional[np.ndarray] = None, g_cost_fn: Optional[Callable[[Iterable[int]], float]] = None, f_set_fn: Optional[Callable[[Iterable[int]], float]] = None, instance: Optional[object] = None, **kwargs) -> List[int]:
    # require explicit evaluation functions or an instance; do not fall back to legacy helpers
    if instance is None and (g_cost_fn is None or f_set_fn is None):
        raise ValueError("ratio_marginal requires either `instance` or BOTH `g_cost_fn` and `f_set_fn`")

    S = []
    remaining = set(range(n))
    order = []
    while remaining:
        best = None
        best_ratio = -np.inf
        for i in remaining:
            # prefer the provided instance methods (simpler wrappers) when available
            if instance is not None:
                base_cost = instance.g_cost(S)
                next_cost = instance.g_cost(S + [i])
                gm = next_cost - base_cost
            else:
                # g_cost_fn guaranteed present by check above
                base_cost = g_cost_fn(S)
                next_cost = g_cost_fn(S + [i])
                gm = next_cost - base_cost
            # compute marginal gain (prefer instance if provided)
            # compute marginal gain via instance or via f_set function (delta of set values)
            if instance is not None:
                fm = instance.delta_for_addition(S, i)[0]
            else:
                # f_set_fn guaranteed present by check above
                fm = float(f_set_fn(S + [i]) - f_set_fn(S))
            # skip negative marginal cost (shouldn't happen); treat zero-cost specially
            if gm < 0:
                continue
            if gm == 0:
                ratio = np.inf if fm > 0 else 0.0
            else:
                ratio = fm / gm
            if ratio > best_ratio:
                best_ratio = ratio
                best = i
        # Stop only when no agent offers positive marginal gain (ratio <= 0 and not infinite)
        if best is None or (best_ratio <= 0 and not np.isinf(best_ratio)):
            break
        S.append(best)
        order.append(best)
        remaining.remove(best)
    return order


def ratio_fg(n: int, answers: np.ndarray, rounds: int = 1, alpha: float = 1.0, beta: float = 1.0, threshold_frac: float = 0.5, adopt_thresholds: Optional[np.ndarray] = None, g_cost_fn: Optional[Callable[[Iterable[int]], float]] = None, f_set_fn: Optional[Callable[[Iterable[int]], float]] = None, instance: Optional[object] = None, **kwargs) -> List[int]:
    # require explicit evaluation functions or instance
    if instance is None and (g_cost_fn is None or f_set_fn is None):
        raise ValueError("ratio_fg requires either `instance` or BOTH `g_cost_fn` and `f_set_fn`")

    S = []
    remaining = set(range(n))
    order = []
    while remaining:
        best = None
        best_ratio = -np.inf
        best_f = -np.inf
        for i in remaining:
            # compute combined f and g for S U {i}
            sel = S + [i]
            if instance is not None:
                f_val = instance.evaluate_set(sel)[0]
                g_val = instance.g_cost(sel)
            else:
                # f_set_fn and g_cost_fn guaranteed present by check above
                f_val = f_set_fn(sel)
                g_val = g_cost_fn(sel)
            if g_val == 0:
                ratio = np.inf if f_val > 0 else 0.0
            else:
                ratio = f_val / g_val
            if ratio > best_ratio or (ratio == best_ratio and f_val > best_f):
                best_ratio = ratio
                best = i
                best_f = f_val
        if best is None or (best_ratio <= 0 and not np.isinf(best_ratio)):
            break
        S.append(best)
        order.append(best)
        remaining.remove(best)
    return order


def greedy_f(n: int, answers: np.ndarray, rounds: int = 1, alpha: float = 1.0, beta: float = 1.0, threshold_frac: float = 0.5, adopt_thresholds: Optional[np.ndarray] = None, g_cost_fn: Optional[Callable[[Iterable[int]], float]] = None, f_set_fn: Optional[Callable[[Iterable[int]], float]] = None, instance: Optional[object] = None, **kwargs) -> List[int]:
    # require instance or f_set_fn; do not fall back
    if instance is None and f_set_fn is None:
        raise ValueError("greedy_f requires either `instance` or `f_set_fn`")

    S = []
    remaining = set(range(n))
    order = []
    while remaining:
        best = None
        best_gain = -np.inf
        for i in remaining:
            if instance is not None:
                fm = instance.delta_for_addition(S, i)[0]
            else:
                # f_set_fn guaranteed present by check above
                fm = float(f_set_fn(S + [i]) - f_set_fn(S))
            if fm > best_gain:
                best_gain = fm
                best = i
        if best is None or best_gain <= 0:
            break
        S.append(best)
        order.append(best)
        remaining.remove(best)
    return order

def greedy_cost(n: int, answers: np.ndarray, rounds: int = 1, alpha: float = 1.0, beta: float = 1.0, threshold_frac: float = 0.5, g_cost_fn: Optional[Callable[[Iterable[int]], float]] = None, instance: Optional[object] = None, **kwargs) -> List[int]:
    # require instance or g_cost_fn
    if instance is None and g_cost_fn is None:
        raise ValueError("greedy_cost requires either `instance` or `g_cost_fn`")

    S = []
    remaining = set(range(n))
    order = []
    while remaining:
        best = None
        best_cost = np.inf
        for i in remaining:
            if instance is not None:
                base_cost = instance.g_cost(S)
                next_cost = instance.g_cost(S + [i])
                gm = next_cost - base_cost
            else:
                # g_cost_fn guaranteed present by check above
                base_cost = g_cost_fn(S)
                next_cost = g_cost_fn(S + [i])
                gm = next_cost - base_cost
            if gm < best_cost:
                best_cost = gm
                best = i
        if best is None:
            break
        S.append(best)
        order.append(best)
        remaining.remove(best)
    return order


def random_select(n: int, seed: Optional[int] = None) -> List[int]:
    rng = np.random.default_rng(seed)
    return list(rng.permutation(n))


def exhaustive_optimal(n: int, answers: np.ndarray, rounds: int = 1, alpha: float = 1.0, beta: float = 1.0, threshold_frac: float = 0.5, theta: float = None, o: int = 15, adopt_thresholds: Optional[np.ndarray] = None, g_cost_fn: Optional[Callable[[Iterable[int]], float]] = None, f_set_fn: Optional[Callable[[Iterable[int]], float]] = None, instance: Optional[object] = None) -> List[int]:
    """Simple exhaustive search (bounded) to find optimal subset.

    Behavior:
    - REQUIRE: either `instance` OR BOTH `f_set_fn` and `g_cost_fn` are provided.
    - Enumerate all subsets up to size `min(o, n)`.
    - Evaluate cost and coverage (using only the provided functions).
    - If theta is provided, consider only subsets with cost <= theta.
    - Among those, pick the subset with maximum coverage f.
    - Return a greedy ordering of its elements (so prefixes are meaningful).
    """
    if instance is None and (f_set_fn is None or g_cost_fn is None):
        raise ValueError("exhaustive_optimal requires either `instance` or BOTH `f_set_fn` and `g_cost_fn`")

    theta_eff = theta if theta is not None else float('inf')
    idxs = list(range(n))
    max_r = min(o, n)

    combos = []  # list of (subset_tuple, cost, f_val)
    for r in range(1, max_r + 1):
        for combo in combinations(idxs, r):
            if instance is not None:
                cost = instance.g_cost(combo)
                raw_f = instance.evaluate_set(combo)[0]
            else:
                cost = g_cost_fn(combo)
                raw_f = f_set_fn(combo)
            # coerce f to scalar if array returned
            if isinstance(raw_f, np.ndarray):
                f_val = float(raw_f.mean())
            else:
                f_val = float(raw_f)
            combos.append((tuple(combo), float(cost), f_val))

    if not combos:
        return []

    # filter by theta if provided
    if theta is not None:
        combos = [c for c in combos if c[1] <= theta_eff]
        if not combos:
            return []

    # pick the subset with max f (tie-breaker: lower cost)
    combos.sort(key=lambda x: (-x[2], x[1]))
    best_set = list(combos[0][0])

    # produce greedy ordering of best_set
    order = []
    remaining = set(best_set)
    S = []
    while remaining:
        best_i = None
        best_gain = -np.inf
        for i in list(remaining):
            if instance is not None:
                gain = instance.delta_for_addition(S, i)[0]
            else:
                raw1 = f_set_fn(S + [i])
                raw0 = f_set_fn(S)
                if isinstance(raw1, np.ndarray) or isinstance(raw0, np.ndarray):
                    gain = float(raw1.mean()) - float(raw0.mean())
                else:
                    gain = float(raw1) - float(raw0)
            if gain > best_gain:
                best_gain = gain
                best_i = i
        if best_i is None:
            best_i = remaining.pop()
        else:
            remaining.remove(best_i)
        order.append(best_i)
        S.append(best_i)

    return order


