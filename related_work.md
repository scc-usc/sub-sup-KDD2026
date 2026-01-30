# Summary: Learning Interpretable Decision Rule Sets

This paper frames the learning of decision rule sets (logical models in Disjunctive Normal Form) as a **regularized submodular maximization** problem. It balances predictive accuracy with interpretability by encouraging sparsity and minimizing rule overlap.

---

### **1. Problem Formulation**
The goal is to select a subset of rules $\mathcal{S}$ from the set of all possible rules to maximize a profit function $V(\mathcal{S})$.

#### **The Objective Function**
The objective is formulated to maximize:
$$V(\mathcal{S}) = g(\mathcal{S}) - \sum_{\mathcal{R} \in \mathcal{S}} c(\mathcal{R})$$

* **Revenue $g(\mathcal{S})$**: A monotone submodular function representing the weighted coverage of positive samples:
    $$g(\mathcal{S}) = (\beta_1 + \beta_2)|\mathcal{X}_{\mathcal{S}}^+|$$
* **Cost $c(\mathcal{R})$**: A modular function penalizing rule complexity and errors:
    $$c(\mathcal{R}) = \beta_0 |\mathcal{X}_{\{\mathcal{R}\}}^-| + \beta_2 |\mathcal{X}_{\{\mathcal{R}\}}^+| + \lambda |\mathcal{R}|$$
    * $\beta_0, \beta_1, \beta_2$: Hyperparameters for miscoverage and overlap penalties.
    * $\lambda$: Penalty for the number of literals in each rule.

### **2. Technical Approach**
The optimization is handled through a two-level nested framework:

#### **Rule Selection (Main Problem)**
Because $V(\mathcal{S})$ is a **regularized submodular function**, the authors employ a **distorted greedy algorithm**. In each iteration $k$, it selects the rule $\mathcal{R}$ that maximizes a distorted marginal gain:
$$\aleph_k(\mathcal{R}) = (1 - 1/K)^{K-k} g(\mathcal{R} | \mathcal{S}) - c(\mathcal{R})$$
This approach provides a $(1 - 1/e)$ approximation guarantee relative to the optimal revenue.

#### **Rule Construction (Subproblem)**
To efficiently find the best rule $\mathcal{R}$ to add, the authors prove that the subproblem objective is a **Difference of Submodular (DS)** functions:
$$v(\mathcal{R}) = u(\mathcal{R}) - w(\mathcal{R})$$
* **$u(\mathcal{R})$ and $w(\mathcal{R})$**: Both are non-negative monotone submodular functions.
* **Optimization**: This is solved using a **Minorize-Maximization (MM)** approach, where modular bounds are used to iteratively refine the rule, supplemented by a local combinatorial search.

---

### **3. Key Findings**
* **Interpretability**: The model explicitly minimizes overlap, ensuring each rule covers distinct parts of the feature space.
* **Scalability**: The algorithm scales linearly with features and samples, making it more practical than integer programming for high-dimensional data.
* **Performance**: Achieves accuracy competitive with state-of-the-art models like RIPPER while maintaining simpler rule structures.


# Summary: Less is More: Fewer Interpretable Region via Submodular Subset Selection

This paper reformulates the image attribution problem—identifying which image regions drive a model's decision—as a **submodular subset selection** task. The goal is to identify a small, dense set of regions that provide high interpretability, even for samples the model misclassifies.

---

### **1. Problem Formulation**
The image $I$ is divided into a set of $m$ sub-regions $V = \{I_1^M, I_2^M, \dots, I_m^M\}$. The task is to select a subset $S \subseteq V$ of size $k$ that maximizes a custom submodular objective function $\mathcal{F}(S)$:

$$\max_{S \subseteq V, |S| \le k} \mathcal{F}(S)$$

#### **The Submodular Objective Function**
The function $\mathcal{F}(S)$ is a weighted combination of four distinct scores designed to capture different aspects of importance:

1.  **Confidence Score ($s_{conf.}$):** Measures the prediction certainty using Evidential Deep Learning (EDL) to ensure selected regions are "In-Distribution."
    $$s_{conf.}(x) = 1 - \frac{K}{\sum_{k_c=1}^K (e_{k_c} + 1)}$$
2.  **Effectiveness Score ($s_{eff.}$):** Encourages diversity by penalizing the selection of regions with redundant semantic features.
    $$s_{eff.}(S) = \sum_{s_i \in S} \min_{s_j \in S, s_i \ne s_j} \text{dist}(F(s_i), F(s_j))$$
3.  **Consistency Score ($s_{cons.}$):** Ensures the combined features of the selected subset align with the target class semantic features $f_s$.
    $$s_{cons.}(S, f_s) = \frac{F(\sum_{I^M \in S} I^M) \cdot f_s}{\|F(\sum_{I^M \in S} I^M)\| \|f_s\|}$$
4.  **Collaboration Score ($s_{colla.}$):** Evaluates the collective impact of the regions by measuring the drop in target semantic response when the subset is removed from the image.
    $$s_{colla.}(S, I, f_s) = 1 - \frac{F(I - \sum_{I^M \in S} I^M) \cdot f_s}{\|F(I - \sum_{I^M \in S} I^M)\| \|f_s\|}$$

---

### **2. Technical Approach**
* **Sub-region Division:** Instead of uniform grid patches, the image is partitioned based on an *a priori* saliency map from an existing attribution method (like HSIC or Grad-CAM) to create semantically meaningful elements.
* **Greedy Optimization:** The authors prove that $\mathcal{F}(S)$ is a monotone submodular function. Consequently, they use a greedy search algorithm, which is theoretically guaranteed to achieve at least a $(1 - 1/e)$ approximation of the optimal solution.

---

### **3. Key Findings**
* **Handling Incorrect Predictions:** Unlike many attribution methods, this approach effectively identifies the "cause of error" in misclassified samples (e.g., identifying background noise that triggered a wrong class).
* **Efficiency:** By selecting fewer but more "dense" regions, the method improves standard metrics like **Deletion** and **Insertion** scores compared to state-of-the-art black-box and white-box methods.
* **Versatility:** The framework is model-agnostic and improves the results of various baseline attribution algorithms across face recognition and fine-grained classification datasets.


# Summary: PRISM - Parameterized Submodular Information Measures

This paper introduces **PRISM**, a framework of parameterized submodular information measures designed for guided subset selection. It allows for data selection that is specifically steered by a query set $\mathcal{Q}$ (representing relevance) and a private set $\mathcal{P}$ (representing redundancy or privacy constraints).

---

### **1. Problem Formulation**
The framework defines three primary information measures based on a submodular function $f$ to guide the selection of a subset $\mathcal{A} \subseteq \mathcal{V}$.

#### **Mathematical Measures**
* **Submodular Mutual Information (SMI):** Models the similarity between the subset $\mathcal{A}$ and query set $\mathcal{Q}$.
    $$I_f(\mathcal{A}; \mathcal{Q}) = f(\mathcal{A}) + f(\mathcal{Q}) - f(\mathcal{A} \cup \mathcal{Q})$$
* **Submodular Conditional Gain (SCG):** Models the diversity of $\mathcal{A}$ relative to a private set $\mathcal{P}$.
    $$f(\mathcal{A} | \mathcal{P}) = f(\mathcal{A} \cup \mathcal{P}) - f(\mathcal{P})$$
* **Submodular Conditional Mutual Information (SCMI):** Simultaneously maximizes relevance to $\mathcal{Q}$ while minimizing similarity to $\mathcal{P}$.
    $$I_f(\mathcal{A}; \mathcal{Q} | \mathcal{P}) = f(\mathcal{A} \cup \mathcal{P}) + f(\mathcal{Q} \cup \mathcal{P}) - f(\mathcal{A} \cup \mathcal{Q} \cup \mathcal{P}) - f(\mathcal{P})$$

### **2. Technical Approach**
The authors instantiate these measures using several classes of submodular functions, each with specific parameters to tune the "sharpness" of the selection:

* **Graph Cut (GC):** Captures pairwise similarities; parameters $\lambda, \eta, \nu$ control the trade-off between diversity and query-relevance.
* **Facility Location (FL):** Models representation. The authors propose **FLVMI** (variant based on the ground set) and **FLQMI** (variant based on the query set) to handle different computational constraints.
* **Log-Determinant (LogDet):** Uses a similarity matrix $\mathbf{S}$. The SMI version is calculated as:
    $$I_f(\mathcal{A}; \mathcal{Q}) = \log \det(\mathbf{I} + \eta \mathbf{S}_{\mathcal{A}, \mathcal{Q}} \mathbf{S}_{\mathcal{Q}, \mathcal{Q}}^{-1} \mathbf{S}_{\mathcal{Q}, \mathcal{A}})$$
* **Optimization:** Since these measures are often submodular (or satisfy restricted submodularity), a **simple greedy algorithm** provides a $(1 - 1/e)$ approximation guarantee for the selection process.

---

### **3. Key Findings**
* **Targeted Learning:** PRISM is significantly more label-efficient than standard active learning. In experiments, it achieved target accuracy using **20x to 50x fewer labels** than random sampling.
* **Privacy-Preserving Selection:** By using the SCG and SCMI formulations, the model can effectively summarize data while ensuring that no information from a sensitive "private set" is leaked into the summary.
* **Scalability:** The framework introduces versions of Facility Location and Graph Cut that scale linearly with the size of the ground set, making it applicable to massive datasets (e.g., ImageNet).
* **Rare Class Discovery:** The method demonstrates a **20-30% gain in accuracy** for rare data slices by using a small query set to "pull" similar examples from an unlabeled pool.



# Summary: DynaAct: Large Language Model Reasoning with Dynamic Action Spaces

Submodularity is the core mathematical mechanism used to solve the subset selection problem for action spaces. It allows the model to shift from using a static or over-broad action space to a compact, step-specific candidate set $\mathcal{A}_t$ that is both relevant and non-redundant.The authors define a submodular objective function:$$F(\mathcal{A}_t; s_t) = \alpha f_{util}(\mathcal{A}_t; s_t) + \beta f_{div}(\mathcal{A}_t)$$Technical Breakdown of Submodular UtilityUtility Term ($f_{util}$): Formulated as $log(\sum_{a \in \mathcal{A}_t} exp(e(s_t)^T e(a)))$, this term ensures the selected actions have high semantic relevance to the current reasoning state $s_t$. It leverages a learned embedding function $e(\cdot)$ trained via Q-learning to prioritize actions that maximize expected future rewards.Diversity Term ($f_{div}$): This is a facility-location style function: $\sum_{a_i \in \mathcal{A}_t} \min_{a_j \in \mathcal{A}_t} (1 - e(a_i)^T e(a_j))$. It penalizes the selection of actions that are too close to each other in the embedding space. This prevents the "compact" action space from being filled with semantically identical candidates (e.g., five different ways of saying "check the units").Diminishing Returns: The submodular property ensures that as the size of the set $\mathcal{A}_t$ increases, the marginal gain of adding a new action decreases. This allows the use of a greedy approximation algorithm to select $m$ actions from a massive proxy space (over 40,000 observations).Optimization Guarantee: Because the function is submodular, the greedy selection provides a theoretical lower bound of $(1 - 1/e)$ relative to the optimal subset. This enables the model to achieve state-of-the-art results on benchmarks like MATH-500 by providing MCTS with high-quality, diverse starting points for search without the latency of exhaustive evaluation.



# Summary:Improving Factuality and Reasoning in Language Models through Multiagent Debate

This paper proposes a method to enhance LLM performance by having multiple model instances engage in a "society of minds" debate.

Core Methodology:
Multiagent Society: Instead of relying on a single agent, the system uses multiple LLM instances (e.g., ChatGPT or Bard) to propose and critique responses.

Iterative Consensus: Agents debate their individual reasoning processes over multiple rounds to arrive at a common final answer.

Plug-and-Play: The approach is a black-box method, requiring no internal model updates, and uses consistent prompts across different tasks.

Key Findings
Reasoning & Accuracy: The debate process significantly improves performance in mathematical and strategic reasoning (e.g., arithmetic and chess move optimality).

Factuality: It reduces "hallucinations" and fallacious answers by forcing models to cross-verify information.

Scalability: Performance generally improves as the number of agents or the number of debate rounds increases.

Applications
The authors demonstrate the framework's effectiveness across various benchmarks, including Grade School Math (GSM8K) and zero-shot Visual Question Answering (VQA).