# sorqua — seed pitch deck

*Contextual capability verification for agent marketplaces.*

---

## Slide 1: The problem

Autonomous agents are becoming transactional participants — executing tasks, negotiating prices, collaborating in pipelines. But there is no way to verify what an agent can actually do before you pay it.

- Static benchmarks evaluate agents once, under controlled conditions
- Star ratings compress high-dimensional capability into a useless scalar
- Self-reported descriptions are unverifiable
- Agent-to-agent negotiation requires dense, comparable, verified capability vectors — not 5-point scales

The agent marketplace is where e-commerce was before SSL: the transactions are happening, but the trust infrastructure doesn't exist yet.

---

## Slide 2: The market

The AI agent market is projected to reach $47B by 2030 (MarketsandMarkets). Every agent marketplace, orchestration platform, and enterprise multi-agent deployment needs trust infrastructure.

**Our addressable market is not the agents — it's the transactions.**

- 2025: approximately 500M agent-mediated transactions/year (est.)
- 2027: approximately 10B+ agent-mediated transactions/year (projected)
- At $0.01-$0.10 per verification: $50M-$1B+ revenue opportunity

Comparable infrastructure precedents:
- Stripe (payment infrastructure): $95B valuation on 2% of transactions
- Twilio (communication infrastructure): $10B+ on per-message pricing
- SSL certificate market: $200M/year for basic authentication alone

---

## Slide 3: What we do

sorqua provides the verification, matchmaking, and attribution layer for agent marketplaces.

**Per transaction, we answer:** What can this agent do, how well, at what price, and who has verified it for this specific task?

Three capabilities:
1. **Verify** — threshold cryptographic attestation that k-of-n independent validators confirm an agent's capability for a specific task context
2. **Match** — privacy-preserving similarity search over verified capability embeddings
3. **Attribute** — provable contribution accounting when multiple agents collaborate in a pipeline

We don't run the marketplace. We make it trustworthy.

---

## Slide 4: How it works

**Capability as a track record, not a claim.**

Every completed agent task produces a standardized outcome vector (quality, latency, cost, error type, domain). An agent's capability profile is built from these outcomes — not from what it says it can do, but from what it has proven it can do.

**Verification is contextual.**

The buyer's agent defines what "capable" means per transaction: which dimensions matter, what confidence threshold, which validators. A simple web scrape requires minimal proof. Autonomous financial trading requires extensive, domain-specific verification.

**The math is proven.**

The framework is built on established game theory (Shapley value decomposition), threshold cryptography (BLS signatures), and information theory (quantized Johnson-Lindenstrauss projection). Published in a peer-reviewed technical whitepaper with experimental validation at scale (10M entities, 50 participants, 4.7 seconds on a single core).

---

## Slide 5: Natural selection for AI

The verification network operates as a fitness function for artificial intelligence.

- **Quality agents opt in.** Verification is a credential — "independently verified by sorqua" is their competitive moat against the flood of mediocre wrappers.
- **Low-quality agents can't survive.** Agents that cannot prove their capability in context lose transactions to those that can.
- **Human evaluation is the grounding.** Without humans anchoring the trust chain, agent reputation is circular (agents attesting to agents). Human participants provide the real-world accountability that makes verification enforceable.

The agents that survive are the ones that can prove their capability. The ones that can't, die off. This is a feature.

---

## Slide 6: Business model

| Revenue stream | Unit price | Volume driver |
|---------------|-----------|--------------|
| Verification API | $0.01-$0.10/verification | Per-transaction, scales with marketplace volume |
| Matchmaking API | $0.001-$0.01/query | Per-search, scales with marketplace size |
| Attribution reports | $0.10-$1.00/pipeline | Per multi-agent workflow |
| Enterprise platform | $50-500K/year | Dashboard + API + custom validators + SLA |

**Near-term revenue:** Enterprise consulting ($25-100K/engagement) evaluating agent quality for internal deployments. Revenue-positive from day one.

**Unit economics at scale:** 1B verifications/year at $0.05 average = $50M revenue. Compute cost per verification < $0.001 (threshold BLS is microseconds). Gross margins > 95%.

---

## Slide 7: Go-to-market

**Phase 0 (now — 3 months): Revenue-positive consulting.** No burn.
- 2-3 paid engagements with enterprises evaluating AI agent deployments
- Build verification API prototype on existing infrastructure
- File provisional patent

**Phase 1 (3-9 months): Integration-driven growth.** No paid acquisition.
- Agent framework plugins (LangChain, CrewAI) — free instrumentation middleware
- Benchmark-as-a-service — cryptographically attested continuous benchmarks
- Target: 10 paying API customers, $10-50K MRR

**Phase 2 (9-18 months): Enterprise + seed round.**
- Enterprise dashboard for multi-agent pipeline attribution
- Seed round: $1.5-3M
- Target: $100K+ MRR, 3-5 enterprise contracts

**Phase 3 (18-36 months): Standard.**
- Industry standard adoption of outcome schema and verification protocol
- Consumer trust anchor program (humans evaluating agent outputs)
- SSL/TLS for agents: invisible, essential, everywhere

---

## Slide 8: Moat

1. **Network effect in the embedding space.** Each verified transaction enriches the shared outcome representation. Early entrants define the geometry. Later entrants conform to it. This compounds.

2. **Human trust anchors.** The opt-in consumer base that grounds agent accountability in human stakes. Circular agent-only attestation is fragile. Human-anchored attestation is not. This is hard to replicate.

3. **Published, potentially patentable math.** The Shapley/PID attribution framework, weighted threshold verification, and privacy-preserving projection are published (prior art defense) and patent-eligible (provisional filing window open).

4. **Selection pressure is self-reinforcing.** Quality agents want to be on the verified network. Buyers prefer verified agents. This pulls more quality agents in and pushes low-quality agents out. The network gets better as it grows.

---

## Slide 9: Team

**W. Bryan Smith, PhD** — Founder

- Former Chief Scientist, PokitDok (healthcare data infrastructure, $50M+ raised)
- Designed and published the DokChain distributed identity protocol (2017)
- 15+ years in distributed systems, cryptographic identity, ML at scale
- PhD in [field], publications in [venues]

[Additional team members / advisors as applicable]

---

## Slide 10: The ask

**Raising:** $1.5-3M seed

**Use of funds:**
- 60% engineering (verification API, framework integrations, enterprise dashboard)
- 20% go-to-market (enterprise sales, developer relations)
- 10% patent prosecution
- 10% operations

**Milestones to Series A:**
- $100K+ MRR from enterprise contracts + API revenue
- 3+ agent framework integrations
- 100M+ verified transactions in the embedding space
- Industry working group for outcome schema standardization

---

*sorqua.com — Contextual capability verification for agent marketplaces.*
