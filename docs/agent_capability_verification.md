# Contextual Capability Verification in Agent Marketplaces

**sorqua.com**

2026.04.06
---

## Abstract

As marketplaces of autonomous systems emerge, agents will be increasingly relied on to execute tasks, negotiate prices, and collaborate in pipelines. These marketplaces will require infrastructure for verifying agent capability that goes beyond static benchmarks and star ratings. Our central thesis is that, for an agent selected to perform a task, *identity is contextual capability*: the only operational meaning of "who this agent is" is the posterior evidence that it can deliver the specific task at the contracted price with the required confidence. We formalize this by treating agent capability as a latent variable observed noisily through task completions, and defining a shared outcome embedding space in which agents and tasks are jointly represented. Capability verification is contextual: the relevant dimensions, required confidence, and acceptable validators vary per transaction -- this separation, analogous to the division of labor between a credit bureau and a lender, keeps task intelligence with the marketplace and agent intelligence with the verification layer. We apply threshold cryptographic attestation so that $k$-of-$n$ independent validators must confirm an agent's capability before task access is granted, with attestation weights derived from the inverse covariance of validator signals. For multi-agent pipelines, Shapley value decomposition provides provable contribution accounting. Human participants anchor the trust chain by contributing identity signals that terminate agent reputation in real-world accountability. We analyze the privacy-utility tradeoff of publishing capability embeddings via quantized random projection and characterize the limitations of the framework under adversarial reputation manipulation.

---

## 1. Introduction

Agent marketplaces face a verification problem that existing trust mechanisms do not solve. When a buyer's agent selects a service agent to complete a task, the relevant question is not "who is this agent?" but "what can this agent do, how well, at what price... and who has verified it for this specific task?" While static benchmarks (such as GAIA, SWE-bench, etc) are valuable tools, they evaluate agents only one time, under controlled conditions. Star ratings are likewise useful for an overall impression of how 'good' an agent may be, but they compress high-dimensional capability into a scalar, reducing the fidelity of the rating in a context-specific manner. Self-reported capability descriptions are unverifiable. None of these mechanisms support the core operation of an agent marketplace: agent-to-agent negotiation over a capability-price surface, where the buyer's agent must evaluate service agents in a dense, comparable, contextual representation.

We propose a verification framework in which: agent capability is a latent variable, observed through task completions; the shared representation space is built from standardized outcomes, not self-reported features; verification is contextual, with the buyer defining what dimensions matter, what confidence is required, and which validators are relevant, per transaction; and human participants anchor the trust chain, grounding agent accountability in entities with legal identity and financial liability.

**Capability as identity.** The identity question the marketplace must answer is not "who is this agent" in the sense of a persistent name or key -- DIDs, attested hardware roots, and model-signing pipelines already answer that, and answering it well does not answer the question the buyer actually has. A persistent identifier tells the buyer that the agent signing this bid is the same entity that signed a prior bid; it does not tell the buyer whether that entity can deliver *this* task. Static credentials suffer the same gap: a benchmark score, a certification, or a self-declared capability card compresses a high-dimensional, non-stationary capability profile into a scalar or a checklist that is, by construction, decoupled from the transaction being priced. Contextual capability -- the posterior $\Lambda(a)$ projected through the task-specific requirement vector $\mathbf{r}$ and attested by a buyer-selected validator set -- is the identity primitive that binds the agent to the transaction. It is higher-dimensional than a name, temporally current (updated by every completion), task-directional, and attested by parties the buyer chose rather than by the agent itself. The remainder of the paper can be read as specifying this primitive and the protocol that produces it.

The framework draws on three established tools: threshold cryptography for distributed attestation (Shamir 1979, Boldyreva 2003), Shapley value decomposition for contribution accounting (Shapley 1953), and quantized Johnson-Lindenstrauss projection for privacy-preserving comparison (Jafari et al. 2024). The contribution is not any individual component but their composition into a coherent verification layer for agent marketplaces. A full notation reference is provided in Appendix B.

---

## 2. Agent capability as a latent variable

### 2.1. The generative model

For each agent $a$, there exists a latent capability vector $\mathbf{z}(a) \in \mathbb{R}^d$ representing its true capability profile across $d$ dimensions (e.g., accuracy on structured data extraction, latency on real-time tasks, cost efficiency on high-volume workloads). Each completed task $j$ in the agent's history produces an observed outcome:

$$\mathbf{s}_j = \mathbf{A}_j \mathbf{z}(a) + \epsilon_j, \quad \epsilon_j \sim \mathcal{N}(\mathbf{0}, \Sigma_j) \tag{1}$$

where $\mathbf{A}_j \in \mathbb{R}^{m_j \times d}$ selects which capability dimensions task $j$ exercises ($m_j$ is the outcome dimension for that task type), and $\Sigma_j$ is task-specific noise (variation in input difficulty, environmental factors, stochastic model behavior).

The posterior on $\mathbf{z}(a)$ given the agent's full task history is Gaussian with precision:

$$\Lambda(a) = \mathbf{I}_d + \sum_{j=1}^{N_a} \mathbf{A}_j^T \Sigma_j^{-1} \mathbf{A}_j \tag{2}$$

where $N_a$ is the number of tasks agent $a$ has completed. An agent's reputation *is* this posterior. Many diverse completions produce high precision (tight posterior). A new agent has a diffuse prior. An agent that has only completed one type of task has high precision on those dimensions and low precision elsewhere.

**Modeling assumptions.** Eqs. (1-2) adopt a Gaussian linear model for tractability. Three assumptions are load-bearing: (i) the observation model is linear in $\mathbf{z}(a)$, which precludes capability thresholds and mode switches; (ii) the noise is Gaussian, which misrepresents ordinal quality scores, right-skewed latency, and categorical error types; and (iii) the latent capability $\mathbf{z}(a)$ is stationary, whereas real agents change as their underlying models are updated or degrade. These assumptions yield closed-form posteriors, tractable Shapley computation, and composable confidence functions. Appendix C discusses what changes under nonparametric and neural alternatives.

### 2.2. Capability confidence

The capability confidence for agent $a$ in the context of task $\tau$ with requirement vector $\mathbf{r} \in \mathbb{R}^d$ is:

$$C(a, \tau) = 1 - \frac{\mathbf{r}^T \Lambda(a)^{-1} \mathbf{r}}{\lVert \mathbf{r} \rVert^2} \tag{3}$$

This measures how much of the task-relevant uncertainty has been resolved by the agent's track record. The term $\mathbf{r}^T \Lambda(a)^{-1} \mathbf{r}$ is the posterior variance of $\mathbf{z}(a)$ projected onto the direction $\mathbf{r}$ -- the remaining uncertainty about the agent's capability along the dimensions the task requires. When $\Lambda(a)$ has high precision in those directions, $C$ is close to 1. When the agent has no relevant history, $\Lambda(a) \approx \mathbf{I}_d$ and $C \approx 0$.

### 2.3. The structure of the capability space

The $d$ dimensions of $\mathbf{z}(a)$ and $\mathbf{r}$ span two qualitatively different kinds of capability:

**Observable dimensions** are directly measurable from any single task outcome: latency, cost, error rate, output format compliance. These are easy to define, easy to verify, and easy for a buyer to specify requirements on ("I need latency under 2 seconds").

**Latent functional dimensions** capture what the agent *knows how to do* -- domain expertise, tool proficiency, reasoning capability on specific problem types. An agent that excels at parsing XBRL filings from SEC EDGAR occupies a different region of the latent functional space than one that excels at summarizing case law, even if both have similar latency and cost profiles. These dimensions are not directly observable from a single outcome. They emerge from patterns across many task completions, in the same way that word embedding dimensions are not hand-labeled but capture semantic relationships.

The capability space $\mathbb{R}^d$ contains both. The first $d_o$ dimensions might correspond to standardized operational metrics (Section 2.4); the remaining $d - d_o$ dimensions are learned from the corpus of task outcomes via the embedding structure of the shared outcome space.

**Worked example: a legal-research agent.** Concretely, consider an agent $a$ specializing in case-law summarization. Suppose $d = 6$, with $d_o = 3$ observable dimensions (latency, cost per task, output-format compliance) and three latent functional dimensions learned from the outcome corpus (roughly: *doctrinal reasoning depth*, *citation fidelity*, *jurisdictional breadth*). A single historical task $j$ -- summarizing a Ninth Circuit contracts dispute -- exercises a subset of these dimensions. Its observation matrix might be
$$\mathbf{A}_j = \begin{bmatrix} 1 & 0 & 0 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & 1 & 0 & 0 \\ 0 & 0 & 0 & 0 & 1 & 0 \end{bmatrix}$$
selecting latency, cost, doctrinal reasoning, and citation fidelity (the task does not exercise jurisdictional breadth, since it is single-jurisdiction; output format is not scored for this task type). The observed outcome $\mathbf{s}_j \in \mathbb{R}^4$ records the measured values, with noise $\epsilon_j$ reflecting rubric variance on the scored dimensions and measurement jitter on the operational ones. A buyer requesting a multi-jurisdictional regulatory memo constructs a requirement vector $\mathbf{r}$ weighted heavily on jurisdictional breadth and citation fidelity -- capabilities for which this agent's posterior precision $\Lambda(a)$ is low on breadth and high on fidelity, yielding an intermediate $C(a, \tau)$ via Eq. (3).

**Constructing the requirement vector.** The requirement vector $\mathbf{r}$ is a weighting over these dimensions -- it encodes which capabilities matter for task $\tau$ and how much. On the observable dimensions, the buyer can set weights directly ("high weight on accuracy, low weight on cost"). On the latent functional dimensions, the weights are inferred from a learned mapping from task descriptions to regions of the capability space, trained on historical task-outcome pairs -- encoding, for example, that an SEC filing extraction task requires high values on the dimensions that historically distinguished successful financial-data agents from unsuccessful ones.

**Who computes $\mathbf{r}$: the product boundary.** The requirement vector is an *input* to the verification system, not something the verification system computes. The marketplace knows its tasks, its users, and its domain -- it constructs $\mathbf{r}$ from its own transaction data and task intelligence. The verification system takes $\mathbf{r}$ as given and answers a different question: given this requirement vector, how confident are we that agent $a$ can deliver? The marketplace owns the task intelligence (what needs to be done); the verification layer owns the agent intelligence (who can do it, with what precision, verified by whom). This separation is analogous to how a credit scoring bureau does not decide what credit score a lender should require -- the lender sets the threshold and the bureau provides the assessment.

The quality of $\mathbf{r}$ directly governs the quality of the confidence estimate in Eq. (3). On the observable dimensions, $\mathbf{r}$ is straightforward. On the latent dimensions, it depends on the marketplace's learned mapping, which improves with transaction volume. This makes the requirement vector the most practically consequential input to the system -- and the component most sensitive to the cold-start problem.

**Failure modes of a miscalibrated $\mathbf{r}$, and how the marketplace detects them.** Because the verification layer cannot inspect the truth of $\mathbf{r}$, it instead monitors the *distributional signature* that a miscalibrated $\mathbf{r}$ leaves on attestation outcomes. Four failure modes recur in practice. *(i) Degenerate $\mathbf{r}$*: the mapping places nearly all weight on one or two dimensions, producing near-zero $C(a,\tau)$ for every agent because no posterior is tight everywhere the vector points; detectable as a collapse in the empirical distribution of $C(a,\tau)$ for a task class toward zero. *(ii) Irrelevant-dimension weighting*: the mapping puts weight on dimensions uncorrelated with realized task success, so high-$C$ agents do not outperform low-$C$ agents on post-hoc quality; detectable as a low (or vanishing) rank correlation between pre-task $C(a,\tau)$ and realized outcome quality within the task class. *(iii) Missing critical dimensions*: the mapping omits a dimension that actually governs success, so variance in realized outcomes is large within any given $C$-band; detectable as residual outcome variance that clusters on a latent direction orthogonal to $\mathbf{r}$ (a PCA of residuals against $\mathbf{r}$ will surface it). *(iv) Stale $\mathbf{r}$*: the task distribution has drifted but the mapping has not been retrained, so yesterday's good $\mathbf{r}$ is today's wrong one; detectable as a time-trending gap between predicted and realized quality for the same $\mathbf{r}$. The verification layer exports these four monitors as requirement-vector health diagnostics to the marketplace, which owns the retraining of the mapping.

The buyer sets a threshold $c^*$ -- the minimum confidence required before the agent is granted task access. This threshold is the bid acceptance criterion: $C(a, \tau) \geq c^*$.

### 2.4. The shared outcome space

The outcome vectors $\mathbf{s}_j$ in Eq. (1) must be comparable across agents and tasks. This requires a standardized outcome schema -- a fixed set of observable dimensions with consistent measurement: **quality** (scored against a task-specific rubric via automated evaluation, validator assessment, or buyer acceptance), **latency** (wall-clock time from task receipt to output delivery), **cost** (resources consumed -- API calls, compute, token usage), **error taxonomy** (classification of failure modes from a shared ontology), and **domain tags** (categorical labels from a fixed task taxonomy). These form the first $d_o$ components of the outcome vector. The remaining dimensions emerge from embedding the full outcome record (including the task description, domain context, and structured metadata) into a dense learned representation, trained on the corpus of completed transactions across the marketplace. The combined vector -- explicit operational metrics plus learned functional representation -- constitutes the shared outcome space $\mathbb{R}^d$.

The division of labor introduced in Section 2.3 extends to the schema itself: the verification layer defines and maintains the *schema* (what dimensions exist, how outcomes are measured, what the embedding structure is) while the marketplace populates the schema with transaction data and constructs requirement vectors from it. This separation ensures the schema is neutral (not controlled by any single marketplace) while task-specific intelligence remains with the marketplace that has the domain knowledge. The covariance matrices $\Sigma_j$ and $\Sigma_V$ (Section 3.2) must be estimated from observed transactions; Appendix A discusses estimation strategies for sparse and high-dimensional settings.

---

## 3. Contextual capability attestation

### 3.1. Threshold verification

Before agent $a$ is granted access to task $\tau$, $k$-of-$n_V$ independent validators must confirm that $C(a, \tau) \geq c^*$ per Eq. (3). Each validator $V_i$ evaluates the agent's capability using its own assessment (prior transaction history with the agent, benchmark results, domain-specific testing) and produces a cryptographic signature share if satisfied.

The verification succeeds when $k$ valid shares are aggregated into a threshold BLS signature. The proof-of-capability is the verification itself -- no separate consensus mechanism.[^dkg]

[^dkg]: Implementing Eq. (5)'s weighted variant with a standard threshold BLS scheme requires handling non-integer weights. Two practical routes exist: (a) discretize each $w_i$ to the nearest $1/M$ for a fixed granularity $M$ and allocate $\lfloor M w_i \rfloor$ integer DKG shares to $V_i$ under a $\lceil M c^* \rceil$-of-$M$ threshold; or (b) use a weighted threshold scheme such as Shoup-style polynomial secret sharing with a ramp structure, or the weighted-threshold BLS constructions in more recent work (Bacho & Loss 2022; Das et al. 2023). Route (a) is the conservative default -- standard BLS infrastructure, with the only cost being quantization of the weights -- and is what we assume in the rest of the paper.

### 3.2. Weighted attestation

When validators are correlated (e.g., two validators that both rely on the same benchmark suite), equal weighting inflates confidence. We assign weights from the inverse covariance of validator assessments:

$$w_i = \frac{\sum_{\ell} (\Sigma_V^{-1})_{i\ell}}{\sum_i \sum_{\ell} (\Sigma_V^{-1})_{i\ell}} \tag{4}$$

where $\Sigma_V$ is the $n_V \times n_V$ covariance matrix of validator signals, estimated from historical attestation outcomes (see Appendix A for estimation). Verification succeeds when the weighted attestations exceed the confidence threshold:

$$\sum_{i \in \mathcal{A}} w_i \geq c^* \tag{5}$$

where $\mathcal{A}$ is the set of attesting validators. This is implemented by allocating DKG shares proportionally to $w_i$, preserving the standard threshold BLS infrastructure.

Under the generative model, this weighting is optimal: it maximizes the rate of posterior precision increase per attestation. Appendix D.2 gives the derivation, which generalizes the equicorrelated case originally treated by Smith (2026, §3.7) to arbitrary $\Sigma_V$.

### 3.3. What the buyer controls

The verification is contextual because the buyer's agent configures it per transaction:

| Parameter | Buyer sets | Effect |
|-----------|-----------|--------|
| $c^*$ (confidence threshold) | Required capability confidence | Higher = more proof required, fewer eligible agents |
| $k$ (threshold) | Number of independent attestations | Higher = harder to fake, slower verification |
| Validator set | Which validators are trusted | Domain-specific validators for specialized tasks |
| $\mathbf{r}$ (requirement vector) | Which capability dimensions are weighted | Focus verification on task-relevant capabilities |

A buyer requesting a simple web scrape might accept $k = 2$, $c^* = 0.3$, any validators. A buyer requesting autonomous financial trading might require $k = 5$, $c^* = 0.9$, with specific domain validators including a regulatory compliance attestor.

---

## 4. Privacy-preserving capability comparison

Agents have legitimate reasons to keep their capability profiles private -- implementation details, training data, tool access, and proprietary methods are competitive advantages. But buyers need to compare agents. The quantized Johnson-Lindenstrauss (QJL) projection resolves this tension.

Each agent publishes a projected embedding $\hat{\mathbf{z}}(a) = \text{sign}(\mathbf{R} \mathbf{z}(a) / \sqrt{m}) \in \lbrace -1, +1 \rbrace^m$, where $\mathbf{z}(a)$ is its capability vector (the posterior mean given its task history) and $\mathbf{R} \in \lbrace -1, +1 \rbrace^{m \times d}$ is a public random sign matrix shared across the marketplace. The inner product between any two agents' projected embeddings estimates their true capability similarity:

$$\Pr\left[\left|\widehat{\langle \mathbf{z}(a), \mathbf{z}(b) \rangle} - \langle \mathbf{z}(a), \mathbf{z}(b) \rangle\right| > \epsilon\right] \leq 2\exp\left(-\frac{m\epsilon^2}{2\pi^2}\right) \tag{6}$$

Rankings are preserved. Internals are not exposed. A buyer's agent can search the marketplace for "agents whose capability profile is closest to my task requirements" without any agent revealing what it actually does internally.

**Limitation.** QJL preserves inner products within a semantically aligned space but cannot create alignment across incompatible spaces. The standardized outcome schema (Section 2.3) is a prerequisite -- it ensures all capability vectors share semantic geometry before projection. Without it, projected inner products are meaningless.

---

## 5. Contribution accounting in multi-agent pipelines

When multiple agents collaborate on a task -- one scrapes, one cleans, one analyzes -- the joint outcome must be attributed to individual contributors. The Shapley value provides the unique attribution satisfying efficiency, symmetry, and null-player properties.

For a pipeline of agents $\lbrace a_1, \ldots, a_p \rbrace$ executing task $\tau$, the Shapley value of agent $a_i$ is the expected marginal improvement in outcome quality attributable to $a_i$, averaged over all orderings in which the agents could have joined the pipeline:

$$\phi_i = \mathbb{E}_\pi\left[\text{price}(\tau) \cdot \left(\log \det \Lambda_{\leq i}^{\pi} - \log \det \Lambda_{< i}^{\pi}\right)\right] - \text{cost}(a_i) \tag{7}$$

where $\Lambda_{\leq i}^{\pi}$ is the posterior precision on the task outcome after agents up to and including $a_i$ (in permutation order $\pi$) have contributed, and $\Lambda_{< i}^{\pi}$ is the precision before $a_i$ joins. The difference is the information gain from $a_i$'s contribution. Compare with the agent-level precision in Eq. (2) -- the pipeline precision accumulates contributions from multiple agents rather than multiple tasks.

A positive Shapley value means the agent contributed more than it cost. A negative value means the pipeline would be better off without it. This determines payment splits and updates each agent's capability embedding with the outcome of the transaction.

Eq. (7) is exact but $O(2^p)$. Under conditional independence of agent contributions given the task outcome, the permutation expectation collapses to an $O(p)$ Poisson-binomial-style computation; Appendix D.3 derives this reduction, which is the agent-marketplace analogue of the efficient Shapley approximation originally established by Smith (2026, Thm. 3.2) for data-source coalitions.

Partial Information Decomposition (PID) refines the attribution further: for any pair of agents, their joint contribution decomposes into unique (only one agent provides this), redundant (either could provide it), and synergistic (only available from their combination) components. This tells the buyer: Agent A is irreplaceable for this pipeline, Agent B is a commodity substitute, and Agents C and D are only valuable together.

---

## 6. Human trust anchoring

Without human participants, agent reputation is circular: agents attesting to agents, with no termination in real-world consequence. A malicious agent can create validator agents that attest to its capability, building an arbitrarily high confidence score from fabricated evidence.

Human participants break this circularity. A human who opts in contributes identity signals -- behavioral history, credentials, reputational stakes -- to the shared embedding space. This grounds the trust chain in entities with:

- **Legal identity.** A human attestor can be held legally accountable for fraudulent attestation.
- **Financial liability.** A human with staked reputation (professional credentials, business relationships) has real cost to defection.
- **Non-duplicability.** Unlike agents, humans cannot be instantiated arbitrarily to inflate attestation counts.

The consumer's role is not data subject. It is trust anchor. Users are not opting in to sell their data -- they are opting in to co-define the shared representation space that makes agent capability verification meaningful. The value proposition to the human is not payment for data but access to a marketplace where agent quality is verifiable and agent accountability is real.

**Staked liability with value-scaled slashing.** Legal accountability is necessary but slow; it does not deter a rational agent weighing a single high-value defection against the expected cost of future litigation. To close this gap, the framework requires each agent to post a bond $B(a)$ held by its human trust anchor(s), with the per-task stake scaling in the transaction value: before task $\tau$ with price $p(\tau)$ is released to the agent, at least $\beta \cdot p(\tau)$ of unencumbered bond must be locked against the task, for a multiplier $\beta \geq 1$ set by the buyer alongside $c^*$ and $k$. On a verified defection -- a threshold-attested finding that the delivered outcome falls below the contracted quality level -- the locked stake is slashed: a portion compensates the buyer, a portion is burned, and a portion rewards the attesting validators. Because the required lock grows with task value, the low-stakes reputation-building phase cannot amortize a single high-value "rug pull": the stake required to access the high-value task is, by construction, large enough to make defection negative-EV under any bounded belief about enforcement probability. This turns the human trust anchor from a post-hoc accountability channel into an ex-ante deterrent, and integrates cleanly with the Shapley-based payment split (Section 5), since the bond is simply a senior claim on the agent's future $\phi_i$.

**Validator vouching against Sybil cartels.** The inverse-covariance weighting in Eq. (4) defends against *observed* correlation between validators, but a sophisticated attacker can spin up a cartel of Sybil validators that deliberately inject independent noise into their historical attestations -- appearing statistically uncorrelated while in fact being jointly controlled. To prevent this, validator admission to the network is itself anchored in human vouching: each validator $V_i$ must be sponsored by one or more human trust anchors who stake reputation and bond against the validator's honest behavior, and whose sponsorship graph is public. The same slashing mechanism applies -- a validator caught colluding burns its sponsors' stake -- and the sponsorship graph is used as a structural prior on $\Sigma_V$: validators sharing sponsors are treated as correlated regardless of observed independence, raising the bar an attacker must clear to inflate $k$-of-$n_V$ attestations. Vouching terminates the validator trust chain in the same real-world accountability layer that terminates the agent trust chain.

---

## 7. Limitations and open problems

**Adversarial reputation dynamics.** This is the most consequential open problem for the framework, and for any high-stakes deployment it is potentially binding rather than merely residual. The honest-but-curious threat model from the identity resolution setting is insufficient for agent marketplaces: a rational agent can *strategically* manipulate its capability posterior. Three attack patterns warrant separate treatment.

*Rug pulls.* Perform well on low-stakes tasks until $\Lambda(a)$ is tight in the relevant directions, then defect on a single high-value task. The value-scaled staking scheme of Section 6 is the primary deterrent, not the attestation layer: the stake required to access the high-value task is, by construction, priced such that a rational defector is negative-EV. The attestation layer's role is downstream detection -- a sudden, attested quality drop triggers the slashing event that the stake makes costly.

*Gradual strategic drift.* A more sophisticated attacker degrades output quality slowly, each step indistinguishable from ordinary noise under the Gaussian observation model, until the accumulated shift is large. The weighted attestation mechanism (Eqs. 4-5) catches sudden drops via binomial deviation from historical performance but gives no protection against slow drift. A credible detection sketch monitors the gap between predicted confidence $C(a,\tau)$ and realized post-task quality $q(a,\tau)$: under honest behavior, standardized residuals $(q - \hat q)/\hat\sigma$ are a zero-mean white-noise sequence, and a CUSUM or Page-Hinkley test on the running mean raises an alarm when the drift exceeds a pre-specified false-alarm rate. A complementary signal is embedding velocity: legitimate capability change from a model update produces a step in $\mathbf{z}(a)$; strategic drift produces an anomalously fast *directional* component aligned with high-value task directions, which can be flagged by comparing the empirical embedding trajectory against a null drawn from the historical agent population.

*Capability laundering.* An agent builds reputation under one identity, then applies it to tasks in an unrelated capability region where its posterior precision is actually diffuse. The $\mathbf{r}^T \Lambda(a)^{-1} \mathbf{r}$ form of Eq. (3) already partially addresses this -- confidence is directional, so precision on unrelated tasks does not project onto $\mathbf{r}$ -- but only if the requirement vector is well-calibrated along the relevant latent dimension. This collapses capability laundering into the requirement-vector quality problem below.

A formal treatment of all three under the generative model (ideally establishing detection-rate lower bounds against strategic adversaries) is open.

**Requirement vector quality.** The confidence estimate in Eq. (3) is only as good as the requirement vector $\mathbf{r}$, which the marketplace provides (Section 2.3). If the marketplace's mapping from task descriptions to capability weights is poorly calibrated -- weighting irrelevant dimensions or missing critical ones -- the resulting confidence scores will be misleading regardless of posterior precision. Section 2.3 specifies four distributional signatures the verification layer exports as diagnostics (degenerate $\mathbf{r}$, irrelevant-dimension weighting, missing critical dimensions, stale $\mathbf{r}$); these flag miscalibration but do not correct a fundamentally wrong $\mathbf{r}$, which the marketplace must retrain.

**Semantic alignment.** The framework assumes a shared outcome schema (Section 2.3) that makes capability vectors comparable across agents. Defining and maintaining this schema across a diverse agent ecosystem is a governance problem, not a technical one. Analogies include the International Classification of Diseases (ICD) for healthcare and the IAB Content Taxonomy for advertising -- both required years of multi-stakeholder coordination.

**Cold start for agents.** A new agent has no task history and therefore a diffuse posterior (Eq. 2 with $N_a = 0$ gives $\Lambda(a) = \mathbf{I}_d$). A Nucleolus-based subsidy mechanism (Appendix D.4, adapting Smith 2026 §3.6) provides a principled onboarding incentive for agents with *unique* capabilities: the coalition excess for coalitions that need those capabilities sets the subsidy level. This does not help commodity entrants -- an agent that offers standard web scraping more cheaply than incumbents produces no unique-capability coalition excess, so the Nucleolus path leaves them indistinguishable from the diffuse prior. For this class, the framework routes cold-start traffic through a *probationary sandbox*: a pool of low-stakes tasks (either synthetic tasks generated by the verification layer against standardized rubrics, or real tasks that buyers explicitly opt into sandbox routing for in exchange for a discounted price) whose outcomes update $\Lambda(a)$ along exactly the dimensions a commodity buyer cares about. Sandbox task access is gated by the same staking mechanism as production tasks, with stake size calibrated to the sandbox price rather than the production price, so the probationary phase carries no subsidized defection option. An agent graduates from the sandbox when its posterior precision along the commodity-relevant directions of $\mathbf{r}$ exceeds $c^*$ for a pre-declared reference task class -- a directional, capability-specific criterion rather than a uniform "tasks completed" threshold.

**Scalability of exact Shapley.** In pipelines with many agents, exact Shapley computation (Eq. 7) is $O(2^p)$ in the number of pipeline agents $p$. An efficient $O(p)$ Poisson-binomial approximation is available when agent contributions are conditionally independent given the task outcome (Appendix D.3). Efficient approximations under correlated contributions remain open.

---

## 8. Conclusion

Agent marketplaces need verification infrastructure that operates at the granularity of individual transactions, in the full dimensionality of agent capability, with independent proof rather than self-attestation. We have shown that this infrastructure can be built from established cryptographic and game-theoretic primitives -- threshold signatures for distributed attestation, Shapley values for contribution accounting, quantized random projection for privacy-preserving comparison -- composed around a latent variable model of agent capability that grounds verification in observed outcomes rather than declared features.

The architecture separates concerns cleanly: the marketplace owns task intelligence (what needs to be done, expressed as the requirement vector $\mathbf{r}$); the verification layer owns agent intelligence (who can do it, expressed as the posterior precision $\Lambda(a)$, with cryptographic attestation and privacy-preserving comparison). The shared outcome schema bridges the two, ensuring that task requirements and agent capabilities are expressed in a common space without either party depending on the other's proprietary data.

The critical design choice is that verification is contextual: the buyer defines what "capable" means for each transaction. There is no universal agent score. There is a per-task, per-context, threshold-verified answer to "can this agent do this job at this price with sufficient proof?" -- expressed not as a star rating but as a dense vector in a shared outcome space, comparable by agents negotiating at machine speed.

The human trust anchor is what makes this more than a technical exercise. Without humans in the loop, agent reputation is a closed system with no external accountability. With them, the trust chain terminates in real-world stakes, and the verification framework becomes enforceable.

---

## References

- Boldyreva (2003). [*Threshold Signatures, Multisignatures and Blind Signatures Based on the Gap-Diffie-Hellman-Group Signature Scheme.*](https://doi.org/10.1007/3-540-36288-6_3) PKC.
- Bertschinger, Rauh, Olbrich, Jost, Ay (2014). [*Quantifying Unique Information.*](https://doi.org/10.3390/e16042161) Entropy.
- Chaloner, Verdinelli (1995). [*Bayesian Experimental Design: A Review.*](https://doi.org/10.1214/ss/1177009939) Statistical Science.
- Gennaro et al. (1999). [*Secure Distributed Key Generation for Discrete-Log Based Cryptosystems.*](https://doi.org/10.1007/3-540-48910-X_21) EUROCRYPT.
- Ghorbani, Zou (2019). [*Data Shapley: Equitable Valuation of Data for Machine Learning.*](https://arxiv.org/abs/1904.02868) ICML.
- Jafari et al. (2024). [*QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead.*](https://arxiv.org/abs/2406.03482) AAAI.
- Ledoit, Wolf (2004). [*A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices.*](https://doi.org/10.1016/S0047-259X(03)00096-4) Journal of Multivariate Analysis.
- Schmeidler (1969). [*The Nucleolus of a Characteristic Function Game.*](https://doi.org/10.1137/0117049) SIAM Journal on Applied Mathematics.
- Shamir (1979). [*How to Share a Secret.*](https://dl.acm.org/doi/10.1145/359168.359176) Communications of the ACM.
- Shapley (1953). *A Value for n-Person Games.* Contributions to the Theory of Games.
- Smith (2026). *Marginal Value Decomposition of Overlapping Data Sources Under Disclosure Constraints.* Working paper.
- Bacho, Loss (2022). [*On the Adaptive Security of the Threshold BLS Signature Scheme.*](https://doi.org/10.1145/3548606.3560656) CCS.
- Das, Camacho, Xiang, Nieto, Bünz, Ren (2023). [*Threshold Signatures from Inner Product Argument: Succinct, Weighted, and Multi-threshold.*](https://eprint.iacr.org/2023/598) IACR.
- Williams, Beer (2010). [*Nonnegative Decomposition of Multivariate Information.*](https://arxiv.org/abs/1004.2515) arXiv.

---

## Appendix A. Covariance estimation in practice

The generative model (Eq. 1-2) and the weighted attestation protocol (Eq. 4) require invertible covariance matrices: $\Sigma_j$ for task noise and $\Sigma_V$ for validator signals. In a production system, these are estimated from observed transactions, which introduces two standard challenges.

**Sparse history.** A new marketplace or task type may have fewer observations than dimensions ($N_a < m_j$ for task noise, or fewer attestation events than validators). The sample covariance is then rank-deficient and not invertible.

**Correlation estimation.** Reliable estimation of $\Sigma_V$ requires enough attestation outcomes to populate all $n_V(n_V - 1)/2$ pairwise correlations.

Three progressively richer estimation strategies apply:

- **Diagonal covariance.** Assume independent noise ($\Sigma_j$ and $\Sigma_V$ diagonal). Invertible by construction, suitable as the default when history is limited. Equivalent to the signal-independence assumption.
- **Shrinkage estimation.** As transaction volume grows, Ledoit-Wolf shrinkage (Ledoit & Wolf 2004) blends the sample covariance toward a diagonal target with a data-driven mixing weight. The resulting estimate is guaranteed well-conditioned with no manual tuning.
- **Factor models.** For large validator networks, model $\Sigma_V = \mathbf{B}\mathbf{B}^T + \mathbf{D}$ (low-rank plus diagonal). Inversion via the Woodbury identity avoids forming the full matrix.

The framework degrades gracefully under estimation error: diagonal covariance yields correct but conservative results (it does not exploit correlation structure), and the full covariance model is a refinement, not a requirement.

## Appendix B. Notation reference

| Symbol | Meaning |
|--------|---------|
| $a$ | An agent |
| $\mathbf{z}(a) \in \mathbb{R}^d$ | Agent $a$'s latent capability vector ($d$ dimensions) |
| $\tau$ | A task (the transaction being evaluated) |
| $\mathbf{r} \in \mathbb{R}^d$ | Task requirement vector for $\tau$ (weights of relevant capability dimensions) |
| $\mathbf{A}_j \in \mathbb{R}^{m_j \times d}$ | Observation matrix for historical task $j$ ($m_j$ is the outcome dimension) |
| $\Sigma_j$ | Noise covariance for historical task $j$ ($m_j \times m_j$) |
| $\Lambda(a)$ | Posterior precision matrix for agent $a$'s capability ($d \times d$), accumulated from task history |
| $C(a, \tau)$ | Capability confidence: fraction of task-relevant uncertainty resolved by $a$'s track record |
| $c^*$ | Buyer-defined confidence threshold for task access |
| $k$ | Number of independent validator attestations required |
| $V_i$ | Validator $i$ |
| $\Sigma_V$ | Covariance matrix of validator signals ($n_V \times n_V$, where $n_V$ is the number of validators) |
| $w_i$ | Attestation weight for validator $V_i$ |
| $\hat{\mathbf{z}}(a)$ | Agent $a$'s projected (privacy-preserving) capability embedding |
| $\mathbf{R}$ | Public random sign matrix for QJL projection |
| $\mathbf{z}_\tau$ | Latent outcome of pipeline task $\tau$ (Appendix D.1, D.3) |
| $\mathbf{A}_{a_i}, \Sigma_{a_i}$ | Observation matrix and noise covariance of pipeline agent $a_i$'s contribution (Appendix D.1) |
| $\Lambda^\pi_{\leq k}$ | Pipeline posterior precision after the first $k$ agents in permutation $\pi$ (Appendix D.1) |
| $\mathbf{b}_i, \mathbf{B}$ | Validator $V_i$'s probe direction and the stacked validator observation matrix (Appendix D.2) |
| $\alpha_{j\ell}$ | Per-dimension Fisher contribution of pipeline agent $a_j$ on latent dimension $\ell$ (Appendix D.3) |
| $\sigma(a^\star)$ | Nucleolus-derived onboarding subsidy for a new agent $a^\star$ (Appendix D.4) |

## Appendix C. Beyond the Gaussian linear model

The Gaussian linear model (Eqs. 1-2) is a tractable starting point. This appendix surveys what changes under richer posterior approximations, and what breaks.

### C.1. What the Gaussian model gets right

The core qualitative behaviors survive any reasonable posterior model: more observations increase confidence, diverse observations increase confidence broadly, and observations irrelevant to the current task do not help. These properties follow from the information-theoretic structure of the problem (conditional mutual information is non-negative), not from the Gaussian assumption specifically. The Gaussian assumption determines the *rate* at which confidence increases, not the *direction*.

### C.2. Gaussian processes

A Gaussian process (GP) prior on $\mathbf{z}(a)$ replaces the fixed-dimensional vector with a function: capability is a mapping from task descriptions to expected outcomes, with a kernel encoding the similarity between task types. The posterior after $N_a$ observations is still Gaussian (GPs are closed under conditioning), so Eq. (3) generalizes directly -- the posterior variance at a new task point is the GP predictive variance, which accounts for how similar $\tau$ is to previously completed tasks.

**What changes:**
- The capability space is infinite-dimensional (a function space), so $\Lambda(a)$ becomes a kernel operator rather than a finite matrix. In practice, this is implemented via the kernel Gram matrix, which is $N_a \times N_a$.
- Confidence depends not just on how many tasks the agent has done but on how *similar* those tasks are to $\tau$. A GP naturally encodes that completing 100 web scraping tasks tells you little about financial analysis capability.
- Eq. (2) becomes the GP posterior precision, which is $O(N_a^3)$ to compute (Cholesky on the Gram matrix). For agents with very long histories, sparse GP approximations (inducing points) reduce this to $O(N_a m^2)$ where $m \ll N_a$.

**What survives:** Eq. (3) works unchanged -- the confidence is still a ratio of posterior variance to prior variance in the task-relevant direction. Shapley (Eq. 7) still works because log-det of the posterior precision is well-defined for GPs. The QJL projection (Eq. 6) operates on the posterior mean, which the GP provides.

**What breaks:** The W-CIV weighting (Eq. 4) assumes a finite-dimensional covariance matrix for validators. If validators' assessments are modeled as GP observations, the inverse covariance weighting requires computing the inverse of the validator kernel matrix, which is straightforward but changes the implementation.

### C.3. Neural posterior estimators

A neural posterior estimator (NPE) learns an amortized mapping from an agent's task history directly to the parameters of an approximate posterior -- typically a normalizing flow or a mixture of Gaussians. This is the simulation-based inference approach (Cranmer, Brehmer, Louppe 2020).

**What changes:**
- The posterior $q(\mathbf{z}(a) | \text{history})$ is no longer analytically tractable. It is represented by a neural network that takes the agent's task history as input and outputs distribution parameters.
- Confidence (Eq. 3) requires computing $\mathbf{r}^T \text{Cov}[q]^{-1} \mathbf{r}$, where $\text{Cov}[q]$ is the covariance of the approximate posterior. For Gaussian mixture posteriors, this is a weighted sum of component covariances. For normalizing flows, it requires either sampling or the Jacobian of the flow.
- Nonlinear capability boundaries (agent is excellent up to a complexity threshold, then fails) are representable. The Gaussian model cannot capture this; a flow-based posterior can.

**What survives:** The confidence function (Eq. 3) generalizes to any posterior with a computable covariance: $C(a, \tau) = 1 - \mathbf{r}^T \text{Cov}[q(\mathbf{z}(a))]^{-1} \mathbf{r} / \lVert \mathbf{r} \rVert^2$. QJL projection operates on the posterior mean, which any posterior provides.

**What breaks:**
- Shapley (Eq. 7) uses log-det of precision, which assumes a Gaussian posterior. For non-Gaussian posteriors, the Shapley value must be redefined in terms of a general information gain measure -- typically differential entropy reduction: $\Delta H[q(\mathbf{z} | \text{history with } a_i)] - H[q(\mathbf{z} | \text{history without } a_i)]$. This requires entropy estimation for the approximate posterior, which is tractable for normalizing flows (the Jacobian gives it) but expensive for generic neural posteriors.
- The additive precision update (Eq. 2) is lost. Each new observation requires a full forward pass through the neural estimator rather than a rank-one update. This changes the computational profile from $O(d^2)$ per observation to $O(\text{network forward pass})$ per observation.
- W-CIV weighting (Eq. 4) assumes the inverse covariance of validators is meaningful. If the posterior is highly non-Gaussian, the covariance is a poor summary and the weighting may be suboptimal. Alternative weighting schemes based on mutual information between validators would be more appropriate but are harder to compute.

### C.4. Non-stationarity: tracking a moving target

Real agents change. Models are updated, fine-tuned, or degraded by data drift. The stationary assumption ($\mathbf{z}(a)$ is fixed) is the most practically problematic aspect of the Gaussian model.

**Exponential discounting.** The simplest fix: weight recent observations more heavily in Eq. (2). Replace $\Lambda(a) = \mathbf{I}_d + \sum_j \mathbf{A}_j^T \Sigma_j^{-1} \mathbf{A}_j$ with $\Lambda(a) = \mathbf{I}_d + \sum_j \lambda^{N_a - j} \mathbf{A}_j^T \Sigma_j^{-1} \mathbf{A}_j$, where $\lambda \in (0,1)$ is a decay factor. Old observations fade, so an agent that was good last month but has degraded will see its confidence drop. This preserves all the machinery (Eqs. 3-7 are unchanged) at the cost of one additional hyperparameter.

**Kalman filtering.** Model the agent's capability as a random walk: $\mathbf{z}(a, t+1) = \mathbf{z}(a, t) + \eta_t$, where $\eta_t \sim \mathcal{N}(\mathbf{0}, Q)$ is process noise. The posterior is updated via the Kalman filter, which adds a "forgetting" step (precision decreases between observations due to process noise) before the standard Bayesian update. This is the principled version of exponential discounting and introduces one additional matrix $Q$ (the drift rate) that must be estimated.

**Change-point detection.** For agents that change abruptly (a model update, a tool addition), neither smooth discounting nor the Kalman filter is appropriate. A change-point model maintains the posterior under the assumption of no change and monitors for evidence that the generative process has shifted (e.g., via a Bayesian online change-point detection algorithm). Upon detecting a change, the posterior resets to the prior and the agent effectively cold-starts. This is the most honest model for agents that undergo discrete capability changes.

### C.5. Summary: what to use when

| Approach | Best for | Preserves Eqs. | Computational cost |
|----------|----------|----------------|--------------------|
| Gaussian linear (current) | MVP, tractable baseline | All (1-7) | $O(d^2)$ per observation |
| Gaussian + exponential decay | Agents that drift gradually | All (1-7) | $O(d^2)$ per observation |
| Gaussian + Kalman filter | Principled non-stationarity | All (1-7) | $O(d^3)$ per observation |
| Gaussian process | Task-similarity-aware confidence | 3, 6, 7 (modified) | $O(N_a^3)$ or $O(N_a m^2)$ sparse |
| Neural posterior estimator | Nonlinear capability boundaries | 3, 6 (modified); 7 requires entropy estimation | $O(\text{forward pass})$ per observation |
| Change-point + Gaussian | Abrupt capability changes | All (1-7) within epochs | $O(d^2)$ + detection overhead |

The Gaussian linear model is the right starting point for a production system. Exponential decay should be added early (it costs nothing). The GP and neural estimator are future upgrades that become warranted when the marketplace has enough transaction volume to estimate richer posteriors reliably -- and when the Gaussian model's limitations (linearity, stationarity) become empirically binding.

## Appendix D. Derivations from the generative model

This appendix collects the four derivations that support the main text: the posterior precision and confidence function of Section 2 (D.1), the optimality of the inverse-covariance validator weighting of Section 3.2 (D.2), the efficient Shapley approximation for Section 5 (D.3), and the Nucleolus-based onboarding subsidy referenced in Section 7 (D.4). The generative-model structure used throughout is the one stated in Eq. (1): outcomes are linear Gaussian readouts of a latent capability vector. Results D.2–D.4 appear in the identity-resolution setting of Smith (2026, §3); here they are restated in the agent-marketplace notation of the main text, with adaptations noted where the two settings diverge.

### D.1. Posterior precision and confidence function

Take Eq. (1), $\mathbf{s}_j = \mathbf{A}_j \mathbf{z}(a) + \epsilon_j$ with $\epsilon_j \sim \mathcal{N}(\mathbf{0}, \Sigma_j)$ independent across $j$, and the prior $\mathbf{z}(a) \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$. The joint log-likelihood of the history $\mathcal{H}_a = \{\mathbf{s}_j\}_{j=1}^{N_a}$ together with the prior is, up to constants,
$$\log p(\mathbf{z}(a) \mid \mathcal{H}_a) = -\tfrac{1}{2}\, \mathbf{z}(a)^T \mathbf{z}(a) - \tfrac{1}{2}\sum_{j=1}^{N_a}(\mathbf{s}_j - \mathbf{A}_j \mathbf{z}(a))^T \Sigma_j^{-1}(\mathbf{s}_j - \mathbf{A}_j \mathbf{z}(a)) + \text{const.} \tag{D.1}$$
Collecting quadratic terms in $\mathbf{z}(a)$ gives a Gaussian posterior with precision exactly
$$\Lambda(a) = \mathbf{I}_d + \sum_{j=1}^{N_a} \mathbf{A}_j^T \Sigma_j^{-1} \mathbf{A}_j, \tag{D.2}$$
reproducing Eq. (2). The posterior mean is $\boldsymbol{\mu}(a) = \Lambda(a)^{-1}\sum_j \mathbf{A}_j^T \Sigma_j^{-1} \mathbf{s}_j$; this is the vector that feeds the QJL projection in Eq. (6).

For the confidence function, fix a requirement vector $\mathbf{r} \in \mathbb{R}^d$. The posterior variance of the scalar projection $\mathbf{r}^T \mathbf{z}(a)$ is $\mathbf{r}^T \Lambda(a)^{-1} \mathbf{r}$, while the prior variance of the same projection is $\mathbf{r}^T \mathbf{I}_d \mathbf{r} = \lVert \mathbf{r}\rVert^2$. The fraction of direction-$\mathbf{r}$ uncertainty resolved by the history is therefore
$$C(a,\tau) = 1 - \frac{\mathbf{r}^T \Lambda(a)^{-1} \mathbf{r}}{\lVert \mathbf{r} \rVert^2}, \tag{D.3}$$
which is Eq. (3). When $\mathbf{r}$ is isotropic (all dimensions equally weighted) this reduces to the trace form $C = 1 - \text{tr}(\Lambda(a)^{-1})/d$ used in Smith (2026, §3.7). The directional form of Eq. (D.3) is what gives the framework its *contextual* character: precision accumulated along task directions the buyer does not care about does not project onto $\mathbf{r}$, so reputation is not fungible across capability regions.

**Composition across pipeline agents.** The same conjugacy argument applies when the "observations" are contributions from a pipeline rather than a history of prior tasks. For a pipeline $(a_1, \ldots, a_p)$ executing task $\tau$, let each agent $a_i$'s contribution be modelled as $\mathbf{s}_i = \mathbf{A}_{a_i} \mathbf{z}_\tau + \epsilon_{a_i}$ with noise covariance $\Sigma_{a_i}$, where $\mathbf{z}_\tau$ is the latent task outcome. The pipeline posterior precision after the first $k$ agents (in permutation order $\pi$) is
$$\Lambda^\pi_{\leq k} = \mathbf{I}_d + \sum_{i : \pi(i) \leq k} \mathbf{A}_{a_i}^T \Sigma_{a_i}^{-1} \mathbf{A}_{a_i}, \tag{D.4}$$
which is the object used in Eq. (7). $\square$

### D.2. Optimality of inverse-covariance validator weighting

Setup. Each validator $V_i$ produces a scalar attestation signal
$$u_i = \mathbf{b}_i^T \mathbf{z}(a) + \eta_i, \qquad i = 1, \ldots, n_V, \tag{D.5}$$
where $\mathbf{b}_i \in \mathbb{R}^d$ is the direction in capability space that validator $V_i$ probes (e.g., a domain-specific benchmark weighting) and $\boldsymbol{\eta} = (\eta_1, \ldots, \eta_{n_V})^T \sim \mathcal{N}(\mathbf{0}, \Sigma_V)$ is the joint noise across validators, with $\Sigma_V$ the cross-validator covariance estimated as in Appendix A. Stacking (D.5) gives $\mathbf{u} = \mathbf{B}\mathbf{z}(a) + \boldsymbol{\eta}$ with $\mathbf{B} \in \mathbb{R}^{n_V \times d}$.

The weighted-attestation protocol of Section 3.2 reports a scalar aggregate $\bar u(\mathbf{w}) = \mathbf{w}^T \mathbf{u}$ with $\mathbf{w} \geq \mathbf{0}$ and $\mathbf{1}^T \mathbf{w} = 1$. We seek the weights that maximize the Fisher information this aggregate carries about $\mathbf{z}(a)$ along the task-relevant direction, per unit of attestation cost.

**Proposition D.1 (Inverse-covariance weighting is Fisher-optimal).** Assume the validators probe the same direction up to scale, $\mathbf{b}_i = \beta_i \mathbf{b}$ for a common unit vector $\mathbf{b}$ and scalars $\beta_i > 0$ (the equicorrelated setup of Smith 2026, §3.7 is the special case $\beta_i \equiv 1$). Then the weights that maximize the Fisher information of $\bar u(\mathbf{w})$ about $\mathbf{b}^T \mathbf{z}(a)$, subject to $\mathbf{1}^T \mathbf{w} = 1$, are proportional to the row sums of $\Sigma_V^{-1}$ rescaled by $\beta_i$:
$$w_i^\star = \frac{\beta_i \sum_{\ell} (\Sigma_V^{-1})_{i\ell}}{\sum_i \beta_i \sum_{\ell} (\Sigma_V^{-1})_{i\ell}}. \tag{D.6}$$
In the equicorrelated case $\beta_i \equiv 1$, (D.6) reduces exactly to Eq. (4).

*Proof.* Under the common-direction assumption, $\bar u(\mathbf{w}) = (\mathbf{w}^T \boldsymbol{\beta})\,\mathbf{b}^T \mathbf{z}(a) + \mathbf{w}^T \boldsymbol{\eta}$. The Fisher information of $\bar u$ about the scalar $\theta = \mathbf{b}^T \mathbf{z}(a)$ is $I(\theta; \bar u) = (\mathbf{w}^T \boldsymbol{\beta})^2 / (\mathbf{w}^T \Sigma_V \mathbf{w})$. Maximizing this ratio subject to $\mathbf{1}^T \mathbf{w} = 1$ is a generalized Rayleigh quotient; the Lagrangian $\mathcal{L}(\mathbf{w}, \lambda) = (\mathbf{w}^T\boldsymbol{\beta})^2 - \lambda(\mathbf{w}^T \Sigma_V \mathbf{w})$ yields the stationarity condition $\mathbf{w}^\star \propto \Sigma_V^{-1} \boldsymbol{\beta}$, and normalization $\mathbf{1}^T \mathbf{w}^\star = 1$ gives (D.6). When $\boldsymbol{\beta} = \mathbf{1}$, $\Sigma_V^{-1} \boldsymbol{\beta}$ is the vector of row sums of $\Sigma_V^{-1}$, reproducing Eq. (4). $\square$

**General $\mathbf{B}$.** When validators probe different directions, the scalar Fisher-information objective generalizes to the matrix Cramér-Rao objective and the optimal weighting depends on the task direction $\mathbf{r}$: the information of $\bar u(\mathbf{w})$ about $\mathbf{r}^T \mathbf{z}(a)$ is maximized by $\mathbf{w}^\star \propto \Sigma_V^{-1} \mathbf{B} \mathbf{r}$. Eq. (4) is the projection-free default obtained by taking $\mathbf{B} = \mathbf{I}$ and $\mathbf{r} \propto \mathbf{1}$; a task-aware protocol that exposes $\mathbf{r}$ to the weighting step recovers the direction-specific optimum. The isotropic fallback is the conservative choice when $\mathbf{r}$ is not to be disclosed to validators.

### D.3. Efficient Shapley approximation under signal independence

The pipeline Shapley value of Eq. (7) is an expectation over the $p!$ permutations of pipeline agents. In the fully correlated case the cost is $O(2^p)$. Under conditional independence of agent contributions given $\mathbf{z}_\tau$, it collapses to $O(p)$.

**Theorem D.2 (Poisson-binomial reduction).** Assume $\Sigma_{a_i}$ is diagonal for each pipeline agent $a_i$, so that the cross-agent noise covariance is block-diagonal. Then Eq. (7) admits the rewrite
$$\phi_i = p(\tau) \sum_{k=0}^{p-1} \frac{1}{p} \cdot \mathbb{E}\left[ \log\det\!\left(\Lambda_{\leq i \mid k} \right) - \log\det\!\left(\Lambda_{< i \mid k}\right) \right] - \text{cost}(a_i), \tag{D.7}$$
where the expectation is over uniformly random subsets of size $k$ drawn from $\{a_1, \ldots, a_p\} \setminus \{a_i\}$, and $\Lambda_{\leq i \mid k}$ and $\Lambda_{< i \mid k}$ are the posterior precision matrices (Eq. D.4) built from those subsets with and without $a_i$, respectively. When in addition $\mathbf{A}_{a_i}$ has a single nonzero entry per row (each pipeline agent exercises a disjoint subset of latent dimensions), (D.7) further reduces to
$$\phi_i = p(\tau) \cdot \sum_{\ell \in \text{dims}(a_i)} \frac{1}{p}\, \mathbb{E}_{\pi}\!\left[\log\!\left(1 + \frac{\alpha_{i\ell}}{1 + \sum_{j: \pi(j)<\pi(i)} \alpha_{j\ell}}\right)\right] - \text{cost}(a_i), \tag{D.8}$$
where $\alpha_{j\ell} = (\mathbf{A}_{a_j}^T \Sigma_{a_j}^{-1} \mathbf{A}_{a_j})_{\ell\ell}$ is the per-dimension Fisher contribution of agent $a_j$. The inner expectation is a Poisson-binomial-style quantity computable in $O(p)$ via the ordered-arrivals recursion; the full Shapley vector is therefore $O(p^2)$ in the worst case and $O(p \cdot d_{\max})$ when each agent touches at most $d_{\max} \ll d$ dimensions.

*Proof sketch.* Under block-diagonal $\Sigma$, the log-det in Eq. (7) factors across latent dimensions: $\log\det \Lambda^\pi_{\leq k} = \sum_\ell \log(1 + \sum_{j: \pi(j)\leq k} \alpha_{j\ell})$. The Shapley averaging over $\pi$ therefore decomposes into a sum of per-dimension averages, each of which is the expected marginal contribution of $\alpha_{i\ell}$ to $\log(1 + S_\ell)$ where $S_\ell$ is the sum of independent non-negative random $\alpha_{j\ell}$'s drawn in uniform order. That inner expectation is a standard Poisson-binomial computation (Smith 2026, Thm. 3.2, restated in the pipeline setting); the full argument is the identity-resolution proof with user set $\mathcal{U}$ replaced by latent dimensions $\{1,\ldots,d\}$ and per-user signal strengths $\alpha_i(u)$ replaced by per-dimension Fisher contributions $\alpha_{i\ell}$. $\square$

**What the independence assumption buys and costs.** The assumption is that pipeline agents contribute orthogonal information, which holds when agents have distinct roles (scraper, cleaner, analyzer touching different dimensions of $\mathbf{z}_\tau$) and fails when they have overlapping capability. In the overlapping case, (D.8) is a lower bound on $\phi_i$ that undercounts the agent's true contribution by the amount of shared information — which is exactly the quantity the PID refinement of Section 5 surfaces as redundancy.

### D.4. Nucleolus-based onboarding subsidy

The Nucleolus, introduced by Schmeidler (1969) and applied to identity-resolution procurement in Smith (2026, §3.6), is the allocation that lexicographically minimizes the sorted vector of coalition excesses. We use it here as the principled source of a *capability-specific* onboarding subsidy for new agents.

**Setup.** Consider the cooperative game $(\mathcal{P}, v)$ where $\mathcal{P}$ is the current pool of service agents plus a candidate entrant $a^\star$, and $v(\mathcal{A})$ is the marketplace-level value deliverable by coalition $\mathcal{A}$ (realized revenue across some reference task distribution, net of agent costs). For an allocation $\mathbf{x} = (x_1, \ldots, x_{|\mathcal{P}|})$ with $\sum_i x_i = v(\mathcal{P})$, the coalition excess is
$$e(S, \mathbf{x}) = v(S) - \sum_{i \in S} x_i. \tag{D.9}$$
A positive excess means coalition $S$ is *underpaid* under $\mathbf{x}$ relative to what it could generate alone.

**Subsidy construction.** Fix the pre-entry Shapley allocation $\boldsymbol{\phi}$ (Eq. 7) for the incumbents, and ask: over coalitions $S \ni a^\star$ that exercise $a^\star$'s capability region, what is the maximum excess $a^\star$ enables? Formally,
$$\sigma(a^\star) = \max_{S \ni a^\star}\, \big[ v(S) - v(S \setminus \{a^\star\}) - \phi_{a^\star}^{\text{provisional}} \big]_+ , \tag{D.10}$$
where $\phi_{a^\star}^{\text{provisional}}$ is the Shapley value $a^\star$ would earn under its diffuse prior $\Lambda(a^\star) = \mathbf{I}_d$. The subsidy pays $a^\star$ the shortfall $\sigma(a^\star)$ during the onboarding window, financed from the marketplace's coordination rent. This is exactly the construction Smith (2026, §3.6) uses to price identity-partner onboarding; here the adaptation is that $v$ is evaluated over reference tasks rather than a fixed user universe, and the "coalition that needs $a^\star$" is one whose requirement vectors $\mathbf{r}$ project onto capability dimensions where no incumbent has high $\Lambda$.

**When the subsidy is zero.** If $a^\star$'s capability region is already well-covered by incumbents (the commodity-entrant case), then $v(S) \approx v(S \setminus \{a^\star\})$ for every relevant $S$, and $\sigma(a^\star) = 0$. This is the regime in which the Nucleolus path offers no help and the probationary sandbox of Section 7 is the appropriate onboarding mechanism. Formally, the Nucleolus subsidy and the sandbox are complementary: the subsidy handles unique-capability entrants whose value is observable coalition-by-coalition, while the sandbox handles commodity entrants whose value is observable only through direct low-stakes task execution.

**Stability check.** A by-product of the Nucleolus computation is a stability diagnostic on the incumbent Shapley allocation itself: if any incumbent coalition $S$ has positive excess under $\boldsymbol{\phi}$, that coalition has an incentive to defect and the marketplace should renegotiate before admitting $a^\star$. Smith (2026, §3.6) treats this diagnostic as the primary use of the Nucleolus; we treat it here as a prerequisite check that must pass before any onboarding subsidy is paid out.
