# Submodular Maximization under Supermodular Constraint: Greedy Guarantees
*Ajitesh Srivastava, Shanghua Teng*

**Accepted at SIGKDD 2026**

Full paper: https://arxiv.org/abs/2602.16240

We consider the problem of maximizing a submodular function subject to supermodular cost constraints. We study this family of fundamental optimization problems under an upper-bound constraint on a supermodular cost function with curvature parameter $\gamma$. We show that our greedy algorithm that iteratively includes elements maximizing the ratio of the objective and constraint functions, achieves a $\left(1 - e^{-(1-\gamma)}\right)$-approximation before stopping. We prove that this approximation is indeed tight for this algorithm. Further, if the objective function has a submodular curvature $c$, then we show that the bound further improves to $\left(1 - (1- (1-c)(1-\gamma))^{1/(1-c)}\right)$, which can be further improved by continuing to violate the constraint. 

## Experiments

To replicate the experiments from the paper, run `experiments\greedy_experiments.ipynb`
