# sorqua consulting playbook

## Purpose

Consulting is phase 0 revenue. It funds the prototype, seeds the embedding space with real outcome data, builds credibility, and produces case studies for the enterprise sales motion. Every engagement should generate: (1) revenue, (2) outcome data, and (3) a referenceable result.

## The offering

**"AI Agent Capability Audit"** — we evaluate your candidate agents or existing agent deployments against your task requirements and deliver a verified capability report with attribution diagnostics.

**Deliverable:** A report containing:
- Per-agent Shapley value (marginal contribution to task outcomes, net of cost)
- PID diagnostic per agent pair (unique vs redundant vs synergistic capability)
- Coverage/quality/operational gap analysis
- Specific recommendations: which agents to keep, cut, or replace

**Engagement structure:** 4-6 weeks, $25-75K depending on scope.

## Target buyers

### Tier 1: Enterprises deploying multi-agent workflows (highest urgency)

These companies are already spending on the problem — they just don't have a framework for it.

**Financial services firms** deploying AI agents for:
- Compliance monitoring (multiple agents checking different regulatory dimensions)
- Research synthesis (agent pipelines: data gathering → analysis → report generation)
- Trading signal generation (multiple model agents contributing to a joint signal)

*Why they buy:* Regulatory pressure to explain AI decisions. "Which agent contributed what to this trading recommendation?" is a compliance question, not just an optimization question. MiFID II, SEC examination priorities, OCC guidance on AI risk all create urgency.

*Who to call:* Head of AI/ML, Chief Data Officer, or Head of Model Risk Management. At the largest firms: the AI governance committee.

*Target firms:* JP Morgan, Goldman Sachs, Citadel, Two Sigma, Bridgewater (quant firms with sophisticated agent deployments). Mid-tier: regional banks and asset managers evaluating agent vendors.

**Healthcare/pharma** deploying AI agents for:
- Clinical decision support (multiple specialist agents contributing to diagnosis)
- Drug discovery pipelines (agents for literature review, molecular simulation, trial design)
- Claims processing automation

*Why they buy:* FDA guidance on AI/ML-based software as a medical device requires explainability. "Which agent in the pipeline contributed to this clinical recommendation?" is a regulatory requirement.

*Who to call:* VP of Data Science, Chief Medical Information Officer, Head of AI Strategy.

*Target firms:* UnitedHealth/Optum, CVS Health/Aetna, large health systems (Kaiser, HCA), pharma (Pfizer, Roche AI units).

**Enterprise IT / consulting firms** deploying agent-driven operations:
- DevOps automation (multi-agent CI/CD, incident response)
- Data engineering pipelines (agent-mediated ETL, quality checking)
- Internal knowledge management (RAG agent pipelines)

*Why they buy:* They're evaluating 5-10 agent vendors and have no principled way to compare them. The audit tells them which vendor to pick and why.

*Who to call:* CTO, VP of Engineering, Head of Platform Engineering. At consulting firms: the AI practice lead.

*Target firms:* Accenture, Deloitte, McKinsey (AI practices evaluating agent tooling for clients). Large enterprises: Fortune 500 companies with active AI agent pilots.

### Tier 2: Agent platform companies (strategic value)

These engagements pay less but produce the most strategic value — integration opportunities, co-marketing, and positioning as the verification standard.

**Agent framework companies:**
- LangChain, CrewAI, AutoGen, Semantic Kernel
- *The pitch:* "We'll build a capability analytics dashboard for your framework users, free. In exchange, we get anonymized outcome telemetry."
- This is a partnership, not a sale. But it can include a paid component ($25-50K) for custom integration work.

**Cloud AI platforms:**
- AWS (Bedrock Agents), Google (Vertex AI agents), Microsoft (Copilot Studio)
- *The pitch:* "Your enterprise customers are asking how to evaluate agent quality. We provide the evaluation framework as a partner service."
- Longer sales cycle but potentially very large (platform partnership deals).

### Tier 3: Agent developers (volume, later)

Individual developers and small teams building agents. Too small for consulting but the target for the self-serve API product in Phase 1.

- Reach them through agent framework integrations (Tier 2)
- The free instrumentation middleware is the acquisition channel
- Convert to paid verification/attestation as the marketplace matures

## Engagement process

**Week 1: Scoping.**
- Understand the client's agent deployment (which agents, what tasks, what metrics they track)
- Define the outcome schema for their domain (what does "quality" mean for their tasks?)
- Agree on evaluation methodology and data access

**Weeks 2-3: Data collection and analysis.**
- Run agents against client's task set (or analyze historical task completions if available)
- Capture standardized outcome vectors
- Compute Shapley values, PID decomposition, gap analysis

**Week 4: Report and recommendations.**
- Deliver the capability report with the waterfall chart and diagnostic breakdown
- Present recommendations: keep/cut/replace per agent
- Quantify expected savings or quality improvement from following recommendations

**Week 5-6 (optional): Implementation support.**
- Help client implement the recommended agent portfolio changes
- Set up ongoing monitoring (seeds the verification API relationship)

## Pricing

| Engagement type | Scope | Price |
|----------------|-------|-------|
| Quick audit | 3-5 agents, single task domain, 3 weeks | $25K |
| Standard audit | 5-15 agents, 2-3 task domains, 5 weeks | $50K |
| Enterprise audit | 15+ agents, multiple domains, pipeline attribution, 6-8 weeks | $75-100K |
| Retainer | Monthly re-computation + monitoring | $10-15K/month |

## How to find the first 3 clients

1. **Warm network.** Bryan's existing network in healthcare data (PokitDok alumni, DokChain Alliance contacts) and enterprise tech. The healthcare angle is strongest given domain expertise.

2. **Conference presence.** AI Engineering Summit, NeurIPS (industry day), HLTH (healthcare), Money20/20 (fintech). Not as a vendor — as a speaker presenting the whitepaper results. The paper is the credibility; the consulting is the follow-up.

3. **Content marketing.** Publish a short version of the agent capability verification paper on arxiv and write a practitioner-facing blog post: "Which of Your AI Agents Are Actually Worth Paying For?" Target Hacker News, AI Twitter, LinkedIn. The Shapley waterfall chart is the hook — it's visual, surprising, and immediately actionable.

4. **Agent framework communities.** LangChain Discord, CrewAI community, AutoGen GitHub discussions. Offer to run the analysis on community members' multi-agent setups for free in exchange for case studies. 2-3 free analyses → published case studies → paid enterprise inquiries.

5. **Direct outreach to AI governance teams.** Financial services firms with published AI governance frameworks (JP Morgan, Goldman) have teams specifically tasked with evaluating AI tools. They have budget and they have the problem. Cold email the Head of AI Governance with the paper and an offer to run a pilot.
