"""Debate-style agent model: compute focal agent's correctness and token-based costs.

The problem: select agents to help agent 0 (focal agent) improve through multi-round debate.
- Coverage: fraction of questions agent 0 answers correctly after learning from selected agents
- Cost: token-based model accounting for initial context and multi-round communication
"""
from typing import Iterable, List, Tuple, Optional
import numpy as np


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


def group_correct_fraction(sel: Iterable[int], answers: np.ndarray, threshold_frac: float = 0.5, rounds: int = 0, adopt_thresholds: Optional[np.ndarray] = None, adoption_mask: Optional[np.ndarray] = None, focal_agent: int = 0) -> float:
    """Agent 0's correctness after multi-round adoption from selected agents.

    The problem: select agents to help agent 0 improve through debate.
    - Agent 0 is always in the communication group (focal agent)
    - Selected agents (sel) provide information to help agent 0 learn
    - Coverage = fraction of questions agent 0 answers correctly after rounds
    
    If adopt_thresholds and adoption_mask are provided, agents who are initially incorrect
    flip to correct with pre-sampled probability when exposed to at least one correct agent.
    adoption_mask shape: (m, n_questions, rounds) with pre-sampled boolean decisions.
    Updates are synchronous per round and allow only incorrect->correct flips.
    """
    if sel is None or (isinstance(sel, (list, tuple)) and len(sel) == 0):
        # Empty selection: just agent 0 alone
        return float(answers[focal_agent, :].mean())
    
    if isinstance(sel, (list, tuple)):
        selected = np.array(sel, dtype=int)
    else:
        sel = np.asarray(sel)
        if sel.dtype == bool:
            selected = np.where(sel)[0]
        else:
            selected = np.array(sel, dtype=int)
    
    # Always include focal agent in communication group
    if focal_agent not in selected:
        communication_group = np.concatenate([[focal_agent], selected])
    else:
        communication_group = selected
    
    # Simulate adoption dynamics
    statuses = answers[communication_group, :].astype(int).copy()
    if rounds > 0 and adoption_mask is not None:
        # simulate rounds of probabilistic adoption
        for r in range(rounds):
            counts = statuses.sum(axis=0)
            others_counts = counts[None, :] - statuses
            exposed = others_counts > 0
            # get pre-sampled adoption decisions for agents in communication group
            adopt_decisions = adoption_mask[communication_group[:, None], np.arange(answers.shape[1])[None, :], r]
            adopt = (statuses == 0) & exposed & adopt_decisions
            if not adopt.any():
                break
            statuses[adopt] = 1
    
    # Return only agent 0's final correctness
    focal_idx = np.where(communication_group == focal_agent)[0][0]
    return float(statuses[focal_idx, :].mean())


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


def group_correct_fraction_from_layers(sel: Iterable[int], answers: np.ndarray, layers: dict, threshold_frac: float = 0.5, min_votes: Optional[int] = None, adoption_mask: Optional[np.ndarray] = None, focal_agent: int = 0) -> float:
    """Agent 0's correctness after multi-round adoption using pre-sampled layers.

    `layers` must be the output of `pre_sample_sampling_layers`.
    If adoption_mask is provided, uses probabilistic adoption based on pre-sampled decisions.
    """
    if sel is None or (isinstance(sel, (list, tuple)) and len(sel) == 0):
        # Empty selection: just agent 0 alone
        return float(answers[focal_agent, :].mean())
    
    if isinstance(sel, (list, tuple)):
        selected = np.array(sel, dtype=int)
    else:
        sel_arr = np.asarray(sel)
        if sel_arr.dtype == bool:
            selected = np.where(sel_arr)[0]
        else:
            selected = np.array(sel_arr, dtype=int)
    
    # Always include focal agent in communication group
    if focal_agent not in selected:
        communication_group = np.concatenate([[focal_agent], selected])
    else:
        communication_group = selected
    
    k = communication_group.size

    rounds = layers['own_mask'].shape[0]
    m = answers.shape[0]
    # statuses for communication group (k x n)
    statuses = answers[communication_group, :].astype(int).copy()
    # inverse mapping from global agent idx -> position in communication group
    inv = np.full(m, -1, dtype=int)
    inv[communication_group] = np.arange(k)

    n_questions = answers.shape[1]
    # Pre-build per-round adjacency matrices (k x k) mapping sampled peers inside communication group
    adj_matrices = []
    for r in range(rounds):
        peers_r = layers['peer_choices'][r]
        A = np.zeros((k, k), dtype=np.uint8)
        for pos in range(k):
            gid = int(communication_group[pos])
            peers = peers_r[gid]
            if peers.size == 0:
                continue
            peer_pos = inv[peers]
            valid = peer_pos >= 0
            if not valid.any():
                continue
            peer_pos = peer_pos[valid]
            A[pos, peer_pos] = 1
        adj_matrices.append(A)

    for r in range(rounds):
        # own_mask_r: shape (m, n); own_mask_sel: (k, n)
        own_mask_r = layers['own_mask'][r]
        own_mask_sel = own_mask_r[communication_group, :]

        # apply peer sampling via matrix multiplication: (A @ statuses) gives (k,n) counts from peers
        A = adj_matrices[r]
        if A.any():
            sampled_counts = A.dot(statuses)  # shape (k,n)
        else:
            sampled_counts = np.zeros_like(statuses, dtype=int)

        # include self-contributions only where own_mask_sel is True and the agent was correct
        if own_mask_sel.any():
            sampled_counts += (statuses & own_mask_sel).astype(np.uint8)

        # Probabilistic adoption: flip if exposed to correct answer AND pre-sampled adoption decision is True
        exposed = sampled_counts > 0
        if adoption_mask is not None:
            adopt_decisions = adoption_mask[communication_group[:, None], np.arange(n_questions)[None, :], r]
            adopt = (statuses == 0) & exposed & adopt_decisions
        else:
            # fallback: deterministic adoption if any sampled influencer was correct
            adopt = (statuses == 0) & exposed
        
        if adopt.any():
            statuses[adopt] = 1

    # Return only agent 0's final correctness
    focal_idx = np.where(communication_group == focal_agent)[0][0]
    return float(statuses[focal_idx, :].mean())
