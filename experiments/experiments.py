"""Experiment utilities for debate selection experiments.

Provides instance generation, vectorized evaluation f(S) and g(k), greedy methods,
optimal brute-force up to size o, runner, and saving utilities.
"""
from typing import List, Tuple, Dict, Iterable, Optional
import os
import numpy as np
import pandas as pd
# canonical algorithm implementations are in `debate_algorithms.py`
from debate_algorithms import (
    ratio_marginal as da_ratio_marginal,
    ratio_fg as da_ratio_fg,
    greedy_f as da_greedy_f,
    greedy_cost as da_greedy_cost,
    random_select as da_random_select,
    exhaustive_optimal as da_exhaustive_optimal,
)
from debate_model import pre_sample_sampling_layers, group_correct_fraction_from_layers, group_correct_fraction


class DebateInstance:
    def __init__(self, A: np.ndarray, rounds: int = 3, alpha: float = 1.0, beta: float = 1.0, threshold_frac: float = 0.5, threshold_mode: str = 'relative', min_votes: int = None, adopt_thresholds: Optional[np.ndarray] = None, c_in: Optional[np.ndarray] = None, c_in_tokens: Optional[np.ndarray] = None, input_token_cost: float = 0.0005, output_token_cost: Optional[float] = None, o_tokens: Optional[np.ndarray] = None, w_read: Optional[np.ndarray] = None, sampling_q: Optional[float or np.ndarray] = None, sampling_alpha: float = 0.1, sampling_seed: Optional[int] = None):
        """A: boolean array shape (m,n): A[i,j]=1 if agent i answers question j correctly.

        threshold_mode: 'relative' (default) uses ceil(threshold_frac * k) where k is current
        selected set size (this CAN be non-monotone as k grows). 'absolute' uses a fixed
        integer `min_votes` (if None it will be set to ceil(threshold_frac * m)). In
        'absolute' mode f(S) is monotone in S.

        adopt_thresholds: optional array length m with per-agent adoption thresholds in [0,1].
        If provided, during simulated rounds agents who were initially incorrect may flip
        to correct for a question if a sufficient fraction of other agents in the selected set
        are correct (>= agent's adopt_threshold). If None, defaults to all ones (no adoption).

        Cost parameters (optional):
        - c_in: monetary startup cost per agent (default 1.0)
        - c_in_tokens: input/context tokens per agent (default 500)
        - input_token_cost: per-token cost for reading inputs (scalar or per-agent array)
        - output_token_cost: per-token cost for producing outputs (scalar or per-agent array). If None, defaults to input_token_cost
        - o_tokens: expected output tokens per agent (default 100)
        - w_read: pairwise read weight matrix (m x m), default zeros
        """
        self.A = A.astype(bool)
        self.m, self.n = A.shape
        self.rounds = rounds
        self.alpha = alpha
        self.beta = beta
        self.threshold_frac = threshold_frac
        self.threshold_mode = threshold_mode
        # only 'absolute' and 'prob' modes supported (no 'relative' thresholds)
        if threshold_mode not in ('absolute', 'prob'):
            raise ValueError("threshold_mode must be 'absolute' or 'prob' (relative mode is not supported)")
        # determine fixed integer vote threshold used for evaluation (monotone)
        self.min_votes = int(min_votes) if min_votes is not None else int(np.ceil(threshold_frac * self.m))
        
        if adopt_thresholds is None:
            self.adopt_thresholds = np.ones(self.m)
        else:
            self.adopt_thresholds = np.asarray(adopt_thresholds)
            if self.adopt_thresholds.size != self.m:
                raise ValueError('adopt_thresholds must be length m')
        
        # Pre-sample adoption decisions for deterministic probabilistic adoption
        # adoption_mask[i,j,r] = True if agent i will adopt correct answer for question j in round r when exposed to correct answers
        self.adoption_seed = sampling_seed if sampling_seed is not None else 42
        rng_adopt = np.random.default_rng(self.adoption_seed)
        self.adoption_mask = np.zeros((self.m, self.n, max(1, self.rounds)), dtype=bool)
        for i in range(self.m):
            for r in range(max(1, self.rounds)):
                self.adoption_mask[i, :, r] = rng_adopt.random(self.n) < self.adopt_thresholds[i]
        # token-based costs
        # initial input tokens per agent
        self.init_tokens = np.full(self.m, 1000.0) if c_in_tokens is None else np.asarray(c_in_tokens, dtype=float)
        if self.init_tokens.size != self.m:
            raise ValueError('c_in_tokens must be scalar or length m')
        # input token cost (scalar or per-agent)
        if np.isscalar(input_token_cost):
            self.input_token_cost = float(input_token_cost)
        else:
            self.input_token_cost = np.asarray(input_token_cost, dtype=float)
            if self.input_token_cost.size != self.m:
                raise ValueError('input_token_cost must be scalar or length m')
        # output tokens per agent
        self.output_tokens = np.full(self.m, 100.0) if o_tokens is None else np.asarray(o_tokens, dtype=float)
        if self.output_tokens.size != self.m:
            raise ValueError('o_tokens must be scalar or length m')
        # output token cost (scalar or per-agent) - defaults to input_token_cost if not provided
        if output_token_cost is None:
            self.output_token_cost = self.input_token_cost
        elif np.isscalar(output_token_cost):
            self.output_token_cost = float(output_token_cost)
        else:
            self.output_token_cost = np.asarray(output_token_cost, dtype=float)
            if self.output_token_cost.size != self.m:
                raise ValueError('output_token_cost must be scalar or length m')
        # sampling-based update params (used when threshold_mode == 'prob')
        self.sampling_q = sampling_q
        self.sampling_alpha = float(sampling_alpha)
        self.sampling_seed = sampling_seed
        # pre-sample sampling layers if using prob mode
        if self.threshold_mode == 'prob':
            self.sampling_layers = pre_sample_sampling_layers(self.m, self.n, self.rounds, self.sampling_alpha, self.sampling_q if self.sampling_q is not None else 0.5, seed=self.sampling_seed)
        else:
            self.sampling_layers = None
        # remove previous c_in, w_read, etc. (not used)
        # self.c_in etc. deprecated for token-only model

    def g_cost(self, sel: Iterable[int]) -> float:
        """Total coordination cost for set sel, using token-only model."""
        from debate_model import coordination_cost_token_model
        return coordination_cost_token_model(sel, rounds=self.rounds, init_tokens=self.init_tokens, input_token_cost=self.input_token_cost, output_tokens=self.output_tokens, output_token_cost=self.output_token_cost)

    def evaluate_set(self, sel: Iterable[int]) -> Tuple[float, float]:
        # handle empty set: just agent 0 alone
        sel = list(sel)
        k = len(sel)
        if k == 0:
            # Agent 0 alone: initial correctness, cost for agent 0
            f = group_correct_fraction([], self.A, threshold_frac=self.threshold_frac, rounds=self.rounds, adopt_thresholds=self.adopt_thresholds, adoption_mask=self.adoption_mask, focal_agent=0)
            g = self.g_cost([0])
            return f, g
        # Compute coverage f: agent 0's correctness after learning from sel
        # Cost g: agent 0 + selected helpers
        if self.threshold_mode == 'prob':
            # use pre-sampled static layers for efficiency
            if self.sampling_layers is None:
                # fallback: pre-sample now
                self.sampling_layers = pre_sample_sampling_layers(self.m, self.n, self.rounds, self.sampling_alpha, self.sampling_q if self.sampling_q is not None else 0.5, seed=self.sampling_seed)
            f = group_correct_fraction_from_layers(sel, self.A, self.sampling_layers, threshold_frac=self.threshold_frac, min_votes=self.min_votes, adoption_mask=self.adoption_mask, focal_agent=0)
        else:
            # absolute mode: all-to-all communication
            f = group_correct_fraction(sel, self.A, threshold_frac=self.threshold_frac, rounds=self.rounds, adopt_thresholds=self.adopt_thresholds, adoption_mask=self.adoption_mask, focal_agent=0)
        
        # Cost: agent 0 + selected helpers (ensure agent 0 is included)
        cost_set = [0] + [i for i in sel if i != 0]
        g = self.g_cost(cost_set)
        return f, g

    def delta_for_addition(self, sel: Iterable[int], i: int) -> Tuple[float, float]:
        sel = list(sel)
        f0, g0 = self.evaluate_set(sel)
        if i in sel:
            return 0.0, 0.0
        sel2 = sel + [i]
        f1, g1 = self.evaluate_set(sel2)
        return f1 - f0, g1 - g0


def _order_to_history(instance: DebateInstance, order: List[int], max_k: Optional[int] = None, theta: Optional[float] = None, allow_one_over: bool = False) -> Tuple[List[int], List[Tuple[float, float]]]:
    """Convert a full ordering into a truncated (S, history) respecting budget and allow_one_over.

    - order: list of agent indices (canonical ordering)
    - max_k: max number of agents to add
    - theta: budget (if None, unlimited)
    - allow_one_over: if True, permit a single addition that causes g > theta, then stop

    Returns: (S, history) where history starts with (0.0, g(∅)) and each addition appends evaluate_set(S)
    """
    m = instance.m
    if max_k is None:
        max_k = m
    # Start with empty set: agent 0 alone
    f_empty, g_empty = instance.evaluate_set([])
    history: List[Tuple[float, float]] = [(f_empty, g_empty)]
    S: List[int] = []
    used_over = False
    for i in order:
        if len(S) >= max_k:
            break
        g_next = instance.g_cost(S + [i])
        if theta is not None and g_next > theta:
            if allow_one_over and not used_over:
                S.append(i)
                history.append(instance.evaluate_set(S))
                used_over = True
                break
            break
        S.append(i)
        history.append(instance.evaluate_set(S))
    return S, history


# Greedy implementations that return (order, history) where history is list of (f,g)

def greedy_ratio_marginal(instance: DebateInstance, max_k: Optional[int] = None, theta: Optional[float] = None, allow_one_over: bool = False) -> Tuple[List[int], List[Tuple[float, float]]]:
    """Wrapper: call canonical `da_ratio_marginal` and convert ordering to (f,g) history respecting budget/allow_one_over."""
    # use the simple function-based API so the algorithm uses instance semantics directly
    order = da_ratio_marginal(instance.m, instance.A, rounds=instance.rounds, alpha=instance.alpha, beta=instance.beta, threshold_frac=instance.threshold_frac, adopt_thresholds=instance.adopt_thresholds, instance=instance)
    return _order_to_history(instance, order, max_k=max_k, theta=theta, allow_one_over=allow_one_over)



def greedy_ratio_fg(instance: DebateInstance, max_k: Optional[int] = None, theta: Optional[float] = None, allow_one_over: bool = False) -> Tuple[List[int], List[Tuple[float, float]]]:
    """Wrapper: call canonical `da_ratio_fg` and convert ordering to (f,g) history respecting budget/allow_one_over."""
    order = da_ratio_fg(instance.m, instance.A, rounds=instance.rounds, alpha=instance.alpha, beta=instance.beta, threshold_frac=instance.threshold_frac, adopt_thresholds=instance.adopt_thresholds, instance=instance)
    return _order_to_history(instance, order, max_k=max_k, theta=theta, allow_one_over=allow_one_over)


def greedy_obj(instance: DebateInstance, max_k: Optional[int] = None, theta: Optional[float] = None, allow_one_over: bool = False) -> Tuple[List[int], List[Tuple[float, float]]]:
    """Wrapper: call canonical `da_greedy_f` and convert ordering to (f,g) history respecting budget/allow_one_over."""
    order = da_greedy_f(instance.m, instance.A, rounds=instance.rounds, alpha=instance.alpha, beta=instance.beta, threshold_frac=instance.threshold_frac, adopt_thresholds=instance.adopt_thresholds, instance=instance)
    return _order_to_history(instance, order, max_k=max_k, theta=theta, allow_one_over=allow_one_over)



def greedy_cost(instance: DebateInstance, max_k: Optional[int] = None, theta: Optional[float] = None, allow_one_over: bool = False) -> Tuple[List[int], List[Tuple[float, float]]]:
    """Wrapper: call canonical `da_greedy_cost` and convert ordering to (f,g) history respecting budget/allow_one_over."""
    order = da_greedy_cost(instance.m, instance.A, rounds=instance.rounds, alpha=instance.alpha, beta=instance.beta, threshold_frac=instance.threshold_frac, instance=instance)
    return _order_to_history(instance, order, max_k=max_k, theta=theta, allow_one_over=allow_one_over)



def random_order(instance: DebateInstance, seed: Optional[int] = None, theta: Optional[float] = None, allow_one_over: bool = False) -> Tuple[List[int], List[Tuple[float, float]]]:
    order = da_random_select(instance.m, seed=seed)
    return _order_to_history(instance, order, max_k=None, theta=theta, allow_one_over=allow_one_over)



def optimal_bruteforce_up_to_o(instance: DebateInstance, o: int = 15, theta: Optional[float] = None) -> Dict[int, Tuple[float, float, List[int]]]:
    """Compute the optimal subsets based on cost thresholds.

    Enumerate all subsets up to size min(o, m), compute f and g, filter to g <= theta if theta provided.
    Divide the cost range into 'o' thresholds, find the subset with highest f for each threshold (<= threshold).
    Return dict mapping threshold index (0 to o-1) to (best_f, g, best_subset).
    """
    m = instance.m
    max_size = min(o, m)
    from itertools import combinations
    import numpy as np

    # collect all subsets up to size max_size
    combos = []
    for k in range(1, max_size + 1):
        for combo in combinations(range(m), k):
            combo_list = list(combo)
            f, g = instance.evaluate_set(combo_list)
            combos.append((combo_list, f, g))

    # filter by theta if provided
    if theta is not None:
        combos = [(s, f, g) for s, f, g in combos if g <= theta]

    if not combos:
        return {}

    # find cost range
    costs = [g for _, _, g in combos]
    min_g = min(costs)
    max_g = max(costs)
    if min_g == max_g:
        thresholds = [max_g]
    else:
        thresholds = np.linspace(min_g, max_g, o + 1)[1:].tolist()

    results = {}
    for idx, thr in enumerate(thresholds):
        candidates = [(s, f, g) for s, f, g in combos if g <= thr]
        if not candidates:
            continue
        # pick the one with max f, tie-breaker lower g
        candidates.sort(key=lambda x: (-x[1], x[2]))
        best_s, best_f, best_g = candidates[0]
        results[idx] = (best_f, best_g, best_s)

    return results


def collect_curves_for_methods(instance: DebateInstance, seed: Optional[int] = None, max_k: Optional[int] = None, o: int = 15, theta: Optional[float] = None, allow_one_over: bool = False) -> Dict[str, List[Tuple[float, float]]]:
    methods = {
        'Ratio-Marginal': greedy_ratio_marginal,
        'Ratio-fg': greedy_ratio_fg,
        'Greedy_coverage': greedy_obj,
        'Greedy_cost': greedy_cost,
        'Random': random_order
    }
    curves = {}
    for name, fn in methods.items():
        if name == 'Random':
            _, history = fn(instance, seed=seed, theta=theta, allow_one_over=allow_one_over)
        else:
            _, history = fn(instance, max_k=max_k, theta=theta, allow_one_over=allow_one_over)
        curves[name] = history
    # optimal curve per k (respect budget theta if provided)
    # If the number of agents exceeds o we do NOT attempt brute-force optimal; return NaN marker
    if instance.m > o:
        curves['opt'] = [(float('nan'), float('nan'))]
    else:
        opt = optimal_bruteforce_up_to_o(instance, o=o, theta=theta)
        opt_curve = []
        for k in sorted(opt.keys()):
            f, g, _ = opt[k]
            opt_curve.append((f, g))
        # Start with empty set: agent 0 alone
        f0, g0 = instance.evaluate_set([])
        curves['opt'] = [(f0, g0)] + opt_curve
    return curves


def save_curves(curves: Dict[str, List[Tuple[float, float]]], out_csv: str):
    # flatten into rows: method,k,f,g
    rows = []
    for name, hist in curves.items():
        for k, (f, g) in enumerate(hist):
            rows.append({'method': name, 'k': k, 'f': f, 'g': g})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def run_grid_experiments(seeds: List[int], params: Dict, out_dir: str = './experiments'):
    """Legacy grid experiment runner. Use run_debate_grid_experiments for full grid support."""
    os.makedirs(out_dir, exist_ok=True)
    all_results = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        p = rng.uniform(params.get('p_low', 0.2), params.get('p_high', 0.8), size=params['m'])
        # build A
        A = np.zeros((params['m'], params['n']), dtype=bool)
        for i in range(params['m']):
            k = int(round(p[i] * params['n']))
            if k > 0:
                idx = rng.choice(params['n'], size=k, replace=False)
                A[i, idx] = True
        # sample adoption thresholds if not provided
        adopt_low = params.get('adopt_low', 0.2)
        adopt_high = params.get('adopt_high', 0.8)
        adopt = rng.uniform(adopt_low, adopt_high, size=params['m'])
        # sample token cost parameters
        init_low, init_high = params.get('init_tokens_range', (800, 1200))
        init_tokens = rng.uniform(init_low, init_high, size=params['m'])
        input_token_cost = params.get('input_token_cost', 0.0005)
        out_low, out_high = params.get('output_tokens_range', (50, 300))
        output_tokens = rng.uniform(out_low, out_high, size=params['m'])
        output_token_cost = params.get('output_token_cost', 0.0005)

        inst = DebateInstance(
            A,
            rounds=params['rounds'],
            alpha=params['alpha'],
            beta=params['beta'],
            threshold_frac=params['tau'],
            adopt_thresholds=adopt,
            c_in_tokens=init_tokens,
            input_token_cost=input_token_cost,
            output_token_cost=output_token_cost,
            o_tokens=output_tokens,
        )
        curves = collect_curves_for_methods(inst, seed=seed, max_k=None, o=params.get('o', 15), theta=params.get('theta'), allow_one_over=params.get('allow_one_over', False))
        csv = os.path.join(out_dir, f'results_seed_{seed}.csv')
        df = save_curves(curves, csv)
        all_results.append({'seed': seed, 'params': params, 'csv': csv})
    return all_results


def run_debate_grid_experiments(
    seeds: List[int] = [0, 1, 2],
    rounds_list: List[int] = [1, 2, 3],
    threshold_modes: List[str] = ['absolute', 'prob'],
    m: int = 100,
    n: int = 1000,
    alpha: float = 1.0,
    beta: float = 1.0,
    tau: float = 0.5,
    min_votes: int = 1,
    o: int = 15,
    budget: int = 50,
    adopt_low: float = 0.5,
    adopt_high: float = 0.7,
    p_low: float = 0.1,
    p_high: float = 0.4,
    cost_correlation: float = 0.6,
    out_dir: str = './results'
):
    """Run grid of debate experiments with focal agent (agent 0) formulation.
    
    Grid dimensions:
    - seeds: random seeds for reproducibility
    - rounds_list: number of debate rounds
    - threshold_modes: 'absolute' (all-to-all) or 'prob' (sparse sampling)
    
    For each configuration:
    - Generates agent capabilities with partial correlation between expertise and cost
    - Runs all greedy algorithms
    - Saves curves to CSV
    - Generates and saves plot
    
    Returns:
        List of dicts with results for each configuration
    """
    import matplotlib.pyplot as plt
    
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'plots'), exist_ok=True)
    
    all_results = []
    total_configs = len(seeds) * len(rounds_list) * len(threshold_modes)
    config_num = 0
    
    for seed in seeds:
        for rounds in rounds_list:
            for threshold_mode in threshold_modes:
                config_num += 1
                print(f"\n{'='*70}")
                print(f"Configuration {config_num}/{total_configs}")
                print(f"seed={seed}, rounds={rounds}, threshold_mode={threshold_mode}")
                print(f"{'='*70}")
                
                # Generate post_tag exactly as in notebook
                if threshold_mode == 'prob':
                    post_tag = f'min1_rounds_{rounds}_m_{m}_n_{n}_seed_{seed}_ICM'
                else:
                    post_tag = f'min1_rounds_{rounds}_m_{m}_n_{n}_seed_{seed}'
                
                # Generate instance exactly as in notebook
                rng = np.random.default_rng(seed)
                x = rng.uniform(0.0, 1.0, size=m)
                p = p_low + (p_high - p_low) * x
                
                A = np.zeros((m, n), dtype=bool)
                for i in range(m):
                    k = int(round(p[i] * n))
                    if k > 0:
                        idx = rng.choice(n, size=k, replace=False)
                        A[i, idx] = True
                
                adopt = rng.uniform(adopt_low, adopt_high, size=m)
                init_tokens = rng.uniform(800, 1200, size=m)
                
                # Partial correlation between cost and expertise
                rho = cost_correlation
                z = rng.uniform(0.0, 1.0, size=m)
                x_cost = rho * x + np.sqrt(1 - rho**2) * z
                input_token_cost = 0.0002 + (0.001 - 0.0002) * x_cost
                
                output_tokens = rng.uniform(50, 300, size=m)
                output_token_cost = 10.0 * input_token_cost
                
                inst = DebateInstance(
                    A, 
                    rounds=rounds, 
                    alpha=alpha, 
                    beta=beta, 
                    threshold_frac=tau, 
                    threshold_mode=threshold_mode, 
                    min_votes=min_votes, 
                    adopt_thresholds=adopt, 
                    c_in_tokens=init_tokens, 
                    input_token_cost=input_token_cost, 
                    output_token_cost=output_token_cost, 
                    o_tokens=output_tokens
                )
                
                print(f'Generated instance: m={m}, n={n}, rounds={rounds}, threshold_mode={threshold_mode}')
                print(f'Actual correlation between p and input_token_cost: {np.corrcoef(p, input_token_cost)[0,1]:.3f}')
                
                # Run algorithms
                curves = collect_curves_for_methods(inst, seed=seed, max_k=None, o=o, theta=budget, allow_one_over=True)
                
                # Save CSV
                out_csv = os.path.join(out_dir, f'results_seed_{seed}.csv')
                df = save_curves(curves, out_csv)
                print(f'Saved curves to {out_csv}')
                
                # Generate plot exactly as in notebook
                fig, ax = plt.subplots(figsize=(7, 5))
                plt.rcParams.update({
                    'font.size': 14, 
                    'axes.titlesize': 16, 
                    'axes.labelsize': 14, 
                    'xtick.labelsize': 14, 
                    'ytick.labelsize': 14, 
                    'legend.fontsize': 12
                })
                
                for method, hist in curves.items():
                    feasible = [(f, g) for (f, g) in hist if g <= 2 * budget]
                    if len(feasible) <= 1:
                        continue
                    gs = [g / n for f, g in feasible]
                    fs = [f for f, g in feasible]
                    ax.plot(gs, fs, marker='o', markersize=10, label=method, linewidth=3)
                
                ax.set_xlabel('Cost per query', fontsize=14)
                ax.set_ylabel('Coverage', fontsize=14)
                ax.legend(fontsize=14)
                ax.tick_params(axis='both', labelsize=14)
                plt.grid(True)
                
                # Save plot with exact naming convention
                plot_path = os.path.join(out_dir, 'plots', f'debate_curves_{post_tag}.png')
                fig.savefig(plot_path, dpi=200, bbox_inches='tight')
                plt.close(fig)
                print(f'Saved plot to {plot_path}')
                
                # Print performance summary
                print(f'\nPerformance at budget={budget}:')
                for method, hist in curves.items():
                    feasible = [(f, g) for (f, g) in hist if g <= budget]
                    if feasible:
                        f_best, g_best = feasible[-1]
                        print(f'  {method:15s}: f={f_best:.3f}, g={g_best:.2f}')
                    else:
                        print(f'  {method:15s}: no feasible prefix under budget')
                
                all_results.append({
                    'seed': seed,
                    'rounds': rounds,
                    'threshold_mode': threshold_mode,
                    'post_tag': post_tag,
                    'csv': out_csv,
                    'plot': plot_path,
                    'curves': curves
                })
    
    print(f"\n{'='*70}")
    print(f"Completed all {total_configs} configurations!")
    print(f"Results saved to {out_dir}")
    print(f"{'='*70}\n")
    
    return all_results

