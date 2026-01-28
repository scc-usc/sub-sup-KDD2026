"""Debate-style agent model: generate agent answers and compute group accuracy and costs.

Cost model: g(S) = alpha * k + beta * rounds * k^2 (k = |S|)
Group correctness: deterministic threshold model — a question is considered answered
correctly by the group if at least `threshold_frac` fraction of selected agents have it
correct (i.e., >= ceil(threshold_frac * k) agents).
"""
from typing import Iterable, List, Tuple, Optional
import numpy as np


def generate_agent_answers(n_agents: int, n_questions: int, p_low: float = 0.2, p_high: float = 0.8, seed: int = None) -> Tuple[np.ndarray, np.ndarray]:
    """Generate per-agent capabilities.

    Returns:
        p: array shape (n_agents,) of base accuracies (fraction of questions each agent
           answers correctly on their own).
        answers: boolean array shape (n_agents, n_questions) where answers[i,t] is True
           if agent i answers question t correctly.

    The generation is deterministic given the RNG seed (we sample a random set of
    questions for each agent of size floor(p_i * n_questions))."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(p_low, p_high, size=n_agents)
    answers = np.zeros((n_agents, n_questions), dtype=bool)
    for i in range(n_agents):
        k = int(round(p[i] * n_questions))
        # pick k questions at random
        if k > 0:
            idx = rng.choice(n_questions, size=k, replace=False)
            answers[i, idx] = True
    return p, answers


def debate_cost(sel: Iterable[int], rounds: int = 1, alpha: float = 1.0, beta: float = 1.0) -> float:
    """Legacy simple debate cost: g(S) = alpha*k + beta*rounds*k^2
    Accepts list/tuple of indices or a boolean mask or numpy array of indices."""
    if sel is None:
        return 0.0
    if isinstance(sel, (list, tuple)):
        k = len(sel)
    else:
        sel = np.asarray(sel)
        if sel.dtype == bool:
            k = int(sel.sum())
        else:
            k = sel.size
    return float(alpha * k + beta * rounds * (k ** 2))


def coordination_cost_token_model(
    sel: Iterable[int],
    rounds: int,
    init_tokens: np.ndarray,
    input_token_cost: float or np.ndarray,
    output_tokens: np.ndarray,
    output_token_cost: float or np.ndarray,
) -> float:
    """Compute coordination cost under token-only model:

    - Each agent i has initial context of `init_tokens[i]` and consumes it every round.
    - Each agent j produces `output_tokens[j]` every round; production cost applies per output token.
    - In round 1 agents read only initial input; in round r>1 agents read initial input + outputs from round r-1.

    Total cost for selected set S:
      consumption_initial = rounds * sum_{i in S} input_token_cost[i] * init_tokens[i]
      consumption_outputs = (rounds - 1) * sum_{i in S} input_token_cost[i] * sum_{j in S} output_tokens[j]
      production_cost = rounds * sum_{j in S} output_token_cost[j] * output_tokens[j]

    Returns float total cost.
    """
    if sel is None:
        return 0.0
    if isinstance(sel, (list, tuple)):
        sel_idx = np.array(sel, dtype=int)
    else:
        sel_arr = np.asarray(sel)
        if sel_arr.dtype == bool:
            sel_idx = np.where(sel_arr)[0]
        else:
            sel_idx = np.array(sel_arr, dtype=int)
    k = sel_idx.size
    if k == 0:
        return 0.0

    init_tokens_sel = init_tokens[sel_idx]
    output_tokens_sel = output_tokens[sel_idx]

    itok = input_token_cost
    otok = output_token_cost
    itok_arr = np.asarray(itok) if not np.isscalar(itok) else np.full(init_tokens.shape, float(itok))
    otok_arr = np.asarray(otok) if not np.isscalar(otok) else np.full(output_tokens.shape, float(otok))

    cons_init = float(rounds * (itok_arr[sel_idx] * init_tokens_sel).sum())
    total_output_tokens = float(output_tokens_sel.sum())
    cons_outputs = float((rounds - 1) * (itok_arr[sel_idx].sum() * total_output_tokens)) if rounds > 1 else 0.0
    prod = float(rounds * (otok_arr[sel_idx] * output_tokens_sel).sum())

    total = cons_init + cons_outputs + prod
    return total


def group_correct_fraction(sel: Iterable[int], answers: np.ndarray, threshold_frac: float = 0.5, rounds: int = 0, adopt_thresholds: Optional[np.ndarray] = None) -> float:
    """Fraction of questions answered correctly by the selected agents under
    threshold model after simulating `rounds` of adoption.

    If adopt_thresholds is provided (length m), agents who are initially incorrect may
    flip to correct if a sufficient fraction of other selected agents are correct
    for that question (>= adopt_threshold). Updates are synchronous per round and allow
    only incorrect->correct flips.
    """
    if sel is None:
        return 0.0
    if isinstance(sel, (list, tuple)):
        k = len(sel)
        if k == 0:
            return 0.0
        selected = np.array(sel, dtype=int)
    else:
        sel = np.asarray(sel)
        if sel.dtype == bool:
            selected = np.where(sel)[0]
            k = selected.size
        else:
            selected = np.array(sel, dtype=int)
            k = selected.size
        if k == 0:
            return 0.0

    statuses = answers[selected, :].astype(int).copy()
    if rounds > 0 and adopt_thresholds is not None:
        # simulate rounds of adoption
        for _ in range(rounds):
            counts = statuses.sum(axis=0)
            others_k = k - 1
            if others_k <= 0:
                break
            others_counts = counts[None, :] - statuses
            agent_thresh = adopt_thresholds[selected]
            needed = np.ceil(agent_thresh * others_k).astype(int)
            adopt = (others_counts >= needed[:, None]) & (statuses == 0)
            if not adopt.any():
                break
            statuses[adopt] = 1

    counts = statuses.sum(axis=0)
    thresh = int(np.ceil(threshold_frac * k))
    correct = (counts >= thresh)
    return float(correct.sum()) / answers.shape[1]


def pre_sample_sampling_layers(m: int, n_questions: int, rounds: int, alpha: float, q: float or np.ndarray, seed: Optional[int] = None):
    """Pre-sample sampling decisions for all agents and rounds.

    Returns a dict with keys:
      - 'own_mask': bool array shape (rounds, m, n_questions)
      - 'peer_choices': list length rounds; each entry is a list length m with numpy arrays of chosen peer indices
    """
    rng = np.random.default_rng(seed)
    q_arr = np.asarray(q)
    if q_arr.size == 1:
        q_arr = np.full(m, float(q_arr))
    else:
        if q_arr.size != m:
            raise ValueError('q must be scalar or length m')

    own_mask = np.zeros((rounds, m, n_questions), dtype=bool)
    peer_choices = []
    agent_indices = np.arange(m)
    for r in range(rounds):
        # own sampling per agent x question
        for i in range(m):
            if q_arr[i] <= 0:
                continue
            own_mask[r, i, :] = rng.random(n_questions) < float(q_arr[i])
        # peer choices per agent
        peers_r = [None] * m
        for i in range(m):
            if m <= 1 or alpha <= 0:
                peers_r[i] = np.array([], dtype=int)
                continue
            s = max(1, int(np.ceil(alpha * (m - 1))))
            others = np.delete(agent_indices, i)
            peers_r[i] = rng.choice(others, size=min(s, others.size), replace=False)
        peer_choices.append(peers_r)

    return {'own_mask': own_mask, 'peer_choices': peer_choices}


def group_correct_fraction_from_layers(sel: Iterable[int], answers: np.ndarray, layers: dict, threshold_frac: float = 0.5, min_votes: Optional[int] = None) -> float:
    """Evaluate coverage for a selected set using pre-sampled layers.

    `layers` must be the output of `pre_sample_sampling_layers`.
    """
    if sel is None:
        return 0.0
    if isinstance(sel, (list, tuple)):
        selected = np.array(sel, dtype=int)
        k = selected.size
        if k == 0:
            return 0.0
    else:
        sel_arr = np.asarray(sel)
        if sel_arr.dtype == bool:
            selected = np.where(sel_arr)[0]
            k = selected.size
        else:
            selected = np.array(sel_arr, dtype=int)
            k = selected.size
        if k == 0:
            return 0.0

    rounds = layers['own_mask'].shape[0]
    m = answers.shape[0]
    # statuses for selected agents (k x n)
    statuses = answers[selected, :].astype(int).copy()
    # inverse mapping from global agent idx -> position in selected array
    inv = np.full(m, -1, dtype=int)
    inv[selected] = np.arange(k)

    n_questions = answers.shape[1]
    # Pre-build per-round adjacency matrices (k x k) mapping sampled peers inside selected
    adj_matrices = []
    for r in range(rounds):
        peers_r = layers['peer_choices'][r]
        A = np.zeros((k, k), dtype=np.uint8)
        for pos in range(k):
            gid = int(selected[pos])
            peers = peers_r[gid]
            if peers.size == 0:
                continue
            peer_pos = inv[peers]
            valid = peer_pos >= 0
            if not valid.any():
                continue
            peer_pos = peer_pos[valid]
            A[pos, peer_pos] = 1
        # Do NOT include self in the adjacency matrix here; self-sampling
        # is handled separately via `layers['own_mask']` (per-agent, per-question).
        # Setting the diagonal to 1 would count self-influence for all questions
        # even when the agent did not sample its own signal (q_i). The diagonal
        # therefore must be left at 0 so that self-influence is controlled by
        # the pre-sampled `own_mask` values.
        adj_matrices.append(A)

    for r in range(rounds):
        # own_mask_r: shape (m, n); own_mask_sel: (k, n)
        own_mask_r = layers['own_mask'][r]
        own_mask_sel = own_mask_r[selected, :]

        # apply peer sampling via matrix multiplication: (A @ statuses) gives (k,n) counts from peers
        A = adj_matrices[r]
        if A.any():
            sampled_counts = A.dot(statuses)  # shape (k,n)
        else:
            sampled_counts = np.zeros_like(statuses, dtype=int)

        # include self-contributions only where own_mask_sel is True and the agent was
        # correct in the previous round. We treat own_mask as a per-question self-link
        # for that round (so own_mask and peer_choices are the same kind of link).
        if own_mask_sel.any():
            sampled_counts += (statuses & own_mask_sel).astype(np.uint8)

        # if any sampled influencer (peers or self when enabled) was correct, become correct
        sampled_any = sampled_counts > 0
        if sampled_any.any():
            statuses[sampled_any] = 1

    counts = statuses.sum(axis=0)
    if min_votes is not None:
        thresh = min(int(min_votes), k)
    else:
        thresh = int(np.ceil(threshold_frac * k))
    correct = (counts >= thresh)
    return float(correct.sum()) / answers.shape[1]


def f_marginal(i: int, sel: Iterable[int], answers: np.ndarray, threshold_frac: float = 0.5, rounds: int = 0, adopt_thresholds: Optional[np.ndarray] = None) -> float:
    """Marginal increase in group correctness when adding agent i to sel."""
    # handle sel types
    if sel is None:
        sel = []
    if isinstance(sel, (list, tuple)):
        S = list(sel)
    else:
        S = list(np.asarray(sel))
    baseline = group_correct_fraction(S, answers, threshold_frac, rounds=rounds, adopt_thresholds=adopt_thresholds)
    if i in S:
        return 0.0
    S.append(i)
    new = group_correct_fraction(S, answers, threshold_frac, rounds=rounds, adopt_thresholds=adopt_thresholds)
    return float(new - baseline)


def g_marginal(i: int, sel: Iterable[int], rounds: int = 1, alpha: float = 1.0, beta: float = 1.0) -> float:
    """Marginal increase in debate cost when adding agent i to sel."""
    if sel is None:
        sel = []
    if isinstance(sel, (list, tuple)):
        S = list(sel)
    else:
        S = list(np.asarray(sel))
    base = debate_cost(S, rounds=rounds, alpha=alpha, beta=beta)
    if i in S:
        return 0.0
    S.append(i)
    new = debate_cost(S, rounds=rounds, alpha=alpha, beta=beta)
    return float(new - base)
