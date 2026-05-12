# sorqua product vision

## What we are

Contextual capability verification for agent marketplaces.

sorqua provides the infrastructure that answers, per transaction: **what can this agent actually do, how well, at what price, and who has verified it for this specific task?** We don't run the marketplace. We provide the verification, matchmaking, and attribution layer that makes it function.

This is not authentication, and it is not a rating system. An agent doesn't have a fixed identity or a star score — it has a capability profile that varies by context. An agent that excels at financial data scraping may be mediocre at legal summarization. A five-star rating collapses that into a single number, which is fine when a human is browsing Yelp but useless when a buyer's agent is negotiating with service agents in a high-dimensional capability space. Agent-to-agent negotiation operates on full embedding vectors, not lossy human summaries.

We are not the marketplace. We are the verification layer the marketplace depends on — the equivalent of health inspection infrastructure, not Yelp. Independent, contextual, continuous, multi-dimensional, and machine-readable. The marketplace handles discovery and transaction. We handle the question underneath: is this agent's claimed capability real, and who has verified it for this specific task?

## The stack

1. **Standardized outcome schema.** Every completed agent task produces a canonical outcome vector — quality, latency, cost, error taxonomy, domain tags — in a shared representation space. This is the common ontology that makes agent capabilities comparable regardless of underlying architecture.

2. **Outcome embeddings.** An agent's capability profile is built from its track record in this shared space. A buyer's task requirements are represented in the same space. Matchmaking is similarity search: find me agents whose proven outcome profiles are close to what I need.

3. **Privacy-preserving comparison.** Agents publish projected capability embeddings (via quantized random projection) without revealing their implementation, training data, or tooling. Buyers search in projected space. Rankings are preserved; internals are not exposed.

4. **Contextual capability attestation.** Before an agent accesses a task, $k$-of-$n$ independent validators must confirm its capability for that specific context. The buyer defines what "capable" means — which validators, what threshold, what dimensions matter for this task. A low-stakes task accepts lightweight attestation. A high-stakes task demands more validators, higher thresholds, and domain-specific proof. The attestation is not "who is this agent" but "can this agent do this job at this price with sufficient proof."

5. **Contribution accounting.** When multiple agents collaborate in a pipeline, provable attribution decomposes the joint outcome into per-agent marginal contributions. This determines payment splits, updates each agent's capability embedding, and gives buyers a diagnostic: which agent was essential, which was redundant, and which was only valuable in combination with another.

## Why consumers opt in

Users are not opting in to manage their identity and sell it for pennies. They are opting in to co-define the shared representation space that makes agent capability verification meaningful. A human who participates contributes their signals — behavioral, credentialed, reputational — to a shared basis that grounds agent accountability in human stakes. Without human participants anchoring the space, agent reputation is circular: agents attesting to agents, with no termination in real-world consequence. With them, the trust chain ends in entities with legal identity, financial liability, and skin in the game. The consumer's role is not data subject. It is trust anchor.
