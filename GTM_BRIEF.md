# sorqua: product and go-to-market brief

## One-liner

Contextual capability verification for agent marketplaces.

## Problem

Agent marketplaces are emerging (OpenAI plugins, Anthropic tool use, LangChain agents, autonomous agent frameworks) but lack trust infrastructure. When a buyer's agent negotiates with service agents to complete a task, there is no verifiable answer to: "Can this agent actually do this job, at this quality, at this price?" The current state is self-reported capability descriptions, anecdotal feedback, and blind trust.

Star ratings don't work here. Agent-to-agent negotiation happens in a high-dimensional capability space, not a 5-point scale. A human browsing Yelp can interpret 4.2 stars. An agent selecting a collaborator needs a dense, comparable, verified capability vector — and needs to know that vector is backed by independent proof, not self-attestation.

## Product

sorqua is the verification, matchmaking, and attribution layer that agent marketplaces depend on. We don't run the marketplace. We answer the question underneath it: is this agent's claimed capability real?

**Core capabilities:**

1. **Capability embeddings.** Agents' track records are represented as dense vectors in a shared outcome space (standardized on quality, latency, cost, error type, domain). Buyers' task requirements are represented in the same space. Matchmaking is similarity search.

2. **Contextual verification.** Before an agent accesses a task, independent validators confirm its capability for that specific context. The buyer defines what "capable" means: which validators, what threshold, what dimensions. Low-stakes tasks accept lightweight verification. High-stakes tasks demand more.

3. **Privacy-preserving comparison.** Agents publish projected capability vectors without revealing their implementation. Buyers search in projected space. Rankings are preserved; internals stay private.

4. **Contribution accounting.** In multi-agent pipelines, provable attribution decomposes the joint outcome per agent. This determines payment, updates reputation, and tells the buyer which agent was essential vs redundant.

5. **Human trust anchoring.** Human participants opt in to co-define the shared representation space, grounding agent accountability in real-world stakes. The trust chain terminates in entities with legal identity and financial liability.

## Customers

**Phase 1: Agent marketplace operators.** Companies building agent marketplaces or multi-agent orchestration platforms. They need trust infrastructure the same way e-commerce platforms needed SSL — the marketplace doesn't function without it, but building it in-house is not their core competency.

- Agent platform companies (LangChain, CrewAI, AutoGen ecosystem)
- Cloud providers adding agent services (AWS Bedrock agents, Google Vertex AI agents)
- Vertical agent marketplaces (legal, finance, healthcare)

**Phase 2: Enterprises deploying multi-agent workflows.** Large organizations running internal agent pipelines who need to verify third-party agent quality and attribute outcomes across pipeline stages.

- Financial services (agent pipelines for compliance, research, trading)
- Healthcare (clinical decision support agents, claims processing agents)
- Enterprise IT (agent-driven DevOps, data engineering pipelines)

**Phase 3: Agent developers.** Individual developers and small teams building agents who need verifiable track records to compete against larger providers. sorqua gives them a portable, cryptographically verified capability profile.

## Revenue model

- **Verification API.** Per-verification pricing for capability attestation. $0.01-$0.10 per verification depending on threshold complexity. High volume, low unit price.
- **Matchmaking API.** Per-query pricing for capability similarity search in the projected embedding space. $0.001-$0.01 per query.
- **Attribution reports.** Per-pipeline Shapley decomposition for multi-agent workflows. $0.10-$1.00 per pipeline, or monthly subscription for high-volume users.
- **Enterprise platform.** Dashboard + API access + custom attestor configuration + SLA. $50-500K/year.

## Competitive landscape

**Nobody does this today.** The agent marketplace space is pre-infrastructure. Current approaches:

- **Agent benchmarks** (GAIA, SWE-bench, AgentBench) — static, one-time evaluations. Not contextual, not continuous, not per-transaction.
- **Marketplace ratings** (star ratings, thumbs up/down) — lossy human interfaces. Useless for agent-to-agent negotiation.
- **Agent registries** (OpenAI plugin store, various agent directories) — self-reported capability descriptions. No verification.
- **fetch.ai, SingularityNET** — decentralized agent exchanges with token economics. Haven't solved the proof-of-contribution problem. Crypto-first rather than capability-first.

sorqua is capability-first. The cryptography is infrastructure, not the product.

## Moat

1. **The embedding space is a network effect.** Each verified transaction enriches the shared outcome representation. Early entrants define the geometry of the capability space. Later entrants must conform to it.
2. **Human trust anchors are hard to replicate.** The opt-in consumer base that grounds agent accountability in human stakes is a defensible asset. Circular agent-only attestation is fragile; human-anchored attestation is not.
3. **The math.** The Shapley/PID/Nucleolus attribution framework, the W-CIV weighted threshold protocol, and the QJL privacy-preserving projection are published (defensible as prior art) and potentially patentable (provisional filing window open).

## Go-to-market

**Phase 0 (now — 3 months): Consulting + prototype.**
- Run 2-3 paid consulting engagements with agent platform companies, demonstrating the Shapley attribution on their multi-agent pipelines.
- Build the verification API prototype on the existing sorqua infrastructure (Next.js, AWS, DynamoDB).
- File provisional patent on the contextual capability attestation method.

**Phase 1 (3-9 months): API launch.**
- Launch verification and matchmaking APIs.
- Integrate with 1-2 agent frameworks (LangChain, CrewAI) as a plugin/middleware.
- Target: 10 paying API customers, $10-50K MRR.

**Phase 2 (9-18 months): Enterprise + funding.**
- Enterprise dashboard for multi-agent pipeline attribution.
- Seed round ($1.5-3M) on the basis of API traction + enterprise pipeline.
- Expand human trust anchor program.

**Phase 3 (18-36 months): Standard.**
- Push for industry standard adoption of the outcome schema and verification protocol.
- The goal is to be to agent marketplaces what SSL/TLS is to e-commerce: invisible, essential, everywhere.

## Strategic realities and how we navigate them

### Why nobody has done this yet

Five structural barriers, each of which informs how we spend:

1. **Chicken-and-egg.** The embedding space is only valuable with enough verified transactions to make capability vectors meaningful. Agents won't participate until there are buyers; buyers won't come until there are verified agents. Every marketplace has this; we have it twice (agents AND humans).

2. **Outcome schema governance.** Who decides what "quality" means across domains? Standardizing the schema is a multi-stakeholder coordination problem that took healthcare 20 years (ICD codes) and advertising 10 years (IAB taxonomy). Nobody wants to go first because the first mover's schema becomes the standard.

3. **No immediate consumer value.** "Help define a shared embedding space for agent verification" is not a value proposition that gets someone to create an account. The human needs something useful now, not the promise of a better agent future.

4. **Verification is selection pressure.** For quality agent developers — those who are genuinely good at clearly defined tasks — verification is obvious upside. It's a credential. "Independently verified by sorqua" is their competitive moat against the flood of mediocre wrappers. For low-quality agents that can't meet the standard, verification is fatal — and that's the point. The network operates as natural selection for artificial intelligence, where human-grounded evaluation is the fitness function. The agents that survive are the ones that can prove their capability in context. The ones that can't, die off. This is a feature, not a barrier — but it means the initial agent participants will self-select for quality, which is exactly the supply side you want to seed a marketplace with.

5. **Unclear payment model.** Who funds the verification layer? Both sides benefit: agents get a credential that differentiates them, buyers get proof that reduces risk. The cost can be split, bundled into marketplace take rates, or funded through a network-level mechanism. The specific model emerges from early traction — trying to design it abstractly before there are transactions is premature.

### How we actually drive participation

**Start where the pain is already monetized.** Don't launch as universal infrastructure. Launch as a specific tool for a specific buyer who is already spending money on the problem:

- **Enterprise AI procurement** is the entry point. Large companies deploying AI agents are already evaluating agent quality through ad hoc manual testing — weeks of engineer time per evaluation. We offer a verified capability report against their task requirements. This is a consulting sale that seeds the embedding space with real outcome data. The enterprise is simultaneously the first buyer, the first source of outcome data, and the first human trust anchor (their employees are the validators).

- **Agent framework instrumentation** is the volume play. Integrate with LangChain or CrewAI as middleware that automatically captures outcome vectors on every task completion. The developer gets free capability analytics. We get the outcome data. The cost to the developer is zero — it's telemetry, not a new workflow. This is how we build the embedding space without asking anyone to explicitly participate in building it.

- **Benchmark-as-a-service with attestation** is the credibility play. Existing benchmarks run once and produce a leaderboard. We offer continuous benchmarking where results are cryptographically attested and published as capability embeddings. Agent developers opt in because "independently verified by sorqua" becomes a marketing asset — like SOC 2 compliance for SaaS.

### The human opt-in comes last, not first

Don't ask consumers to participate in "defining an embedding space." Ask them to evaluate agent outputs. The UX is: "Was this agent's work good? Rate this output." Familiar, fast, requires no understanding of the underlying framework. The embedding space definition is a byproduct of their evaluation activity, not something they consciously construct.

The value proposition to the human is concrete: "Help verify agent quality and get access to a marketplace where the agents are actually proven to work." The trust anchor role is real but invisible — they contribute it by participating, not by understanding it.

### Who pays

The marketplace operator pays, the same way Visa charges merchants and not cardholders. sorqua charges marketplace operators for verification infrastructure. The operator bundles it into their take rate. The agent developer and the buyer never see a separate verification fee. This removes the payment ambiguity and aligns incentives: the marketplace operator wants trust infrastructure because it increases transaction volume and justifies their cut.

### Spending discipline

This is a long play. The two-sided marketplace is notoriously hard and most attempts die during the chicken-and-egg phase by spending too fast on the wrong side. Our approach:

- **Phase 0 is revenue-positive.** Consulting engagements fund the prototype and produce the seed data. No burn.
- **Phase 1 spends on integration, not acquisition.** Agent framework plugins and benchmark attestation bring agents and outcome data into the system as a side effect of tools developers already want. No paid user acquisition.
- **Phase 2 is the first real spend.** Enterprise sales require a sales team and the seed round funds it. But by this point we have outcome data, framework integrations, and paying consulting clients as proof points.
- **The human opt-in is phase 3 spend.** Only invest in consumer acquisition after the embedding space is rich enough that "verified agent quality" is a tangible benefit, not a promise.
