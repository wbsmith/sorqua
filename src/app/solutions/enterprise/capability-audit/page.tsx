import type { Metadata } from "next";
import Link from "next/link";
import {
  Search,
  Network,
  GitBranch,
  Award,
  ArrowRight,
  CheckCircle2,
  Clock,
  FileText,
  Sigma,
  Layers,
  AlertCircle,
  Eye,
} from "lucide-react";
import Navbar from "@/components/layout/Navbar";
import Footer from "@/components/layout/Footer";
import Card from "@/components/ui/Card";
import Button from "@/components/ui/Button";
import FadeIn from "@/components/marketing/FadeIn";
import JsonLd from "@/components/seo/JsonLd";

const TITLE = "AI Agent Capability Audit for Enterprises";
const DESCRIPTION =
  "A 4–6 week capability audit of your deployed or candidate AI agents. Shapley-based attribution diagnostics, per-agent capability vectors, and keep/cut/replace recommendations. $25–100K, three tiers.";
const PATH = "/solutions/enterprise/capability-audit";

export const metadata: Metadata = {
  title: TITLE,
  description: DESCRIPTION,
  alternates: { canonical: PATH },
  openGraph: { title: TITLE, description: DESCRIPTION, type: "website", url: PATH },
};

const serviceSchema = {
  "@context": "https://schema.org",
  "@type": "ProfessionalService",
  name: "AI Agent Capability Audit",
  serviceType: "AI agent evaluation and attribution consulting",
  provider: { "@type": "Organization", name: "sorqua", url: "https://sorqua.com" },
  areaServed: "Worldwide",
  description: DESCRIPTION,
  knowsAbout: [
    "AI agent evaluation",
    "Shapley value attribution",
    "multi-agent pipeline diagnostics",
    "AI model risk management",
    "AI capability verification",
    "agent benchmarking",
    "model attribution",
    "AI governance",
    "MiFID II AI compliance",
    "SEC model risk",
  ],
  offers: {
    "@type": "Offer",
    priceCurrency: "USD",
    priceSpecification: {
      "@type": "PriceSpecification",
      minPrice: 25000,
      maxPrice: 100000,
      priceCurrency: "USD",
    },
    availability: "https://schema.org/InStock",
  },
};

const faqs = [
  {
    q: "What is an AI agent capability audit?",
    a: "A structured evaluation of your AI agents — whether candidates you're considering or systems already in production — that produces per-agent capability vectors across the task dimensions that matter to you. For multi-agent pipelines, we compute Shapley-based attribution so you can see each agent's marginal contribution to outcomes. The deliverable is a report telling you which agents to keep, cut, or replace, and why.",
  },
  {
    q: "Who should commission a capability audit?",
    a: "Enterprises evaluating 5–15+ AI agents from different vendors with no principled way to compare them. Financial services firms with model risk requirements (MiFID II, SEC, OCC). Healthcare/pharma operations with explainability needs (FDA). Any organization running multi-agent workflows where it's unclear which agent is creating value and which is freeloading on the others.",
  },
  {
    q: "How is Shapley-based attribution different from agent-level benchmarks?",
    a: "Public benchmarks score agents in isolation against synthetic tasks. Shapley attribution measures each agent's marginal contribution to your actual production pipeline against your real outcomes. Two agents that look identical on benchmarks can have wildly different Shapley values in your specific workflow — and that's the number that matters for keep/cut/replace decisions.",
  },
  {
    q: "Do you require access to our agents' internals?",
    a: "No. We work from observable inputs, outputs, and outcomes. Where we need to compare embeddings or capability profiles across agents from different vendors, we use privacy-preserving projections (quantized Johnson-Lindenstrauss) so that vendor IP and your sensitive data both remain protected.",
  },
  {
    q: "What's the difference between this and the Value Thread Audit?",
    a: "The Value Thread Audit is broader and upstream — it maps your entire data → BI → AI spend to outcomes, agents or no agents. The Capability Audit is narrower and downstream — it dissects multi-agent systems specifically. Many engagements run the value audit first and the capability audit second when warranted.",
  },
  {
    q: "Can the audit support regulatory or compliance reporting?",
    a: "Yes. The capability vectors and Shapley attribution diagnostics are designed to map cleanly to model risk frameworks (SR 11-7 for US banking, MiFID II, FDA model explainability requirements). We deliver the audit artifacts in a form your compliance and risk teams can incorporate into their existing reporting.",
  },
];

const faqSchema = {
  "@context": "https://schema.org",
  "@type": "FAQPage",
  mainEntity: faqs.map((f) => ({
    "@type": "Question",
    name: f.q,
    acceptedAnswer: { "@type": "Answer", text: f.a },
  })),
};

const breadcrumbSchema = {
  "@context": "https://schema.org",
  "@type": "BreadcrumbList",
  itemListElement: [
    { "@type": "ListItem", position: 1, name: "Solutions", item: "https://sorqua.com/solutions" },
    {
      "@type": "ListItem",
      position: 2,
      name: "Enterprise",
      item: "https://sorqua.com/solutions/enterprise",
    },
    {
      "@type": "ListItem",
      position: 3,
      name: "Capability Audit",
      item: `https://sorqua.com${PATH}`,
    },
  ],
};

const pains = [
  {
    icon: Layers,
    title: "Five vendors, no principled way to compare.",
    description:
      "Each vendor's pitch deck claims best-in-class. Each vendor's benchmark is the one they win. You need an apples-to-apples score against your tasks, not theirs.",
  },
  {
    icon: AlertCircle,
    title: "Pipeline outcomes are good, contributions are murky.",
    description:
      "Your multi-agent workflow is producing acceptable results — and you have no idea which agent is doing the work. When one of them gets expensive or unreliable, you can't tell what removing it costs.",
  },
  {
    icon: Eye,
    title: "Risk and compliance want explainability you don't have.",
    description:
      "Model risk, MiFID II, SR 11-7, FDA reviewers — they need per-component attribution and verifiable capability claims. Vendor self-attestation isn't enough.",
  },
];

const deliverables = [
  "Per-agent capability vectors across the task dimensions you care about (quality, latency, cost, error mode, domain coverage)",
  "Shapley value decomposition for each agent in your multi-agent pipeline — marginal contribution to outcomes",
  "Comparative analysis: vendor A vs. vendor B vs. open-weight on your specific workflows",
  "Failure-mode taxonomy: where each agent breaks, and at what rate",
  "Privacy-enhancing comparison methodology (no need to expose your prompts or data to compare across vendors)",
  "Keep / cut / replace recommendations with quantified impact",
  "Compliance-ready artifacts mapping to SR 11-7, MiFID II, or FDA model risk frameworks as applicable",
];

const phases = [
  {
    step: "Week 1",
    icon: Search,
    title: "Scoping",
    description:
      "Identify the agents in scope, the task dimensions that matter to your business, and the outcome data we'll use as ground truth. Define success criteria before measurement begins.",
  },
  {
    step: "Weeks 2–3",
    icon: Network,
    title: "Data collection & instrumentation",
    description:
      "Light-weight instrumentation of the agent pipeline (we don't ask you to re-architect anything). Capture inputs, outputs, costs, latencies, and outcome signals. Build the capability vectors.",
  },
  {
    step: "Week 4",
    icon: Sigma,
    title: "Attribution analysis",
    description:
      "Compute Shapley decomposition across the multi-agent pipeline. Cross-validate against held-out outcome data. Identify capability gaps, redundancies, and outright failures.",
  },
  {
    step: "Weeks 5–6",
    icon: FileText,
    title: "Report & recommendations",
    description:
      "Findings deck with per-agent verdict (keep/cut/replace), quantified impact estimates, and compliance-ready artifacts. Read-out sessions for your sponsor, risk team, and procurement.",
  },
];

const tiers = [
  {
    name: "Quick",
    price: "$25K",
    timeline: "3 weeks",
    scope: "3–5 agents, single task domain, no pipeline attribution",
    features: [
      "Per-agent capability vectors",
      "Side-by-side comparison against your tasks",
      "Failure-mode taxonomy",
      "Keep/cut/replace recommendations",
    ],
  },
  {
    name: "Standard",
    price: "$50K",
    timeline: "5 weeks",
    scope: "5–15 agents, 2–3 task domains, basic pipeline attribution",
    features: [
      "Everything in Quick",
      "Shapley attribution across single pipeline",
      "Multi-domain capability comparison",
      "Privacy-preserving cross-vendor analysis",
      "Two read-out sessions",
    ],
    popular: true,
  },
  {
    name: "Enterprise",
    price: "$75–100K",
    timeline: "6–8 weeks",
    scope: "15+ agents, multiple domains, full pipeline attribution, compliance artifacts",
    features: [
      "Everything in Standard",
      "Full Shapley decomposition across all pipelines",
      "Compliance-ready artifacts (SR 11-7, MiFID II, FDA)",
      "Implementation support for keep/cut/replace decisions",
      "30 days of post-engagement Slack/email support",
    ],
  },
];

export default function CapabilityAuditPage() {
  return (
    <>
      <JsonLd data={[serviceSchema, faqSchema, breadcrumbSchema]} />
      <Navbar />
      <main className="min-h-screen pt-24">
        {/* Hero */}
        <section className="py-20 px-4 sm:px-6 lg:px-8">
          <div className="max-w-4xl mx-auto text-center">
            <h2 className="text-sm sm:text-base font-mono uppercase tracking-widest text-primary mb-6">
              AI Agent Capability Audit · 4–6 Weeks · $25–100K
            </h2>
            <h1 className="text-4xl sm:text-5xl font-bold tracking-tight mb-6">
              Which of your AI agents are{" "}
              <span className="gradient-text">actually doing the work?</span>
            </h1>
            <p className="text-xl text-text-secondary max-w-3xl mx-auto mb-10">
              A capability audit that evaluates your deployed or candidate
              agents against your tasks, computes Shapley-based attribution
              across multi-agent pipelines, and tells you exactly which agents
              to keep, cut, or replace — with compliance-ready artifacts where
              regulators care.
            </p>
            <Link href="/contact?audience=enterprise&offer=capability-audit">
              <Button size="lg">
                Book a 30-Minute Scoping Call{" "}
                <ArrowRight className="w-5 h-5 ml-2" />
              </Button>
            </Link>
          </div>
        </section>

        {/* Pains */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8 bg-surface-elevated">
            <div className="max-w-7xl mx-auto">
              <div className="text-center mb-16">
                <h2 className="text-3xl sm:text-4xl font-bold mb-4">
                  When the capability audit pays for itself
                </h2>
              </div>
              <div className="grid md:grid-cols-3 gap-8">
                {pains.map((p) => (
                  <Card key={p.title} glow>
                    <p.icon className="w-10 h-10 text-text-muted mb-4" />
                    <h3 className="text-xl font-semibold mb-2">{p.title}</h3>
                    <p className="text-text-secondary">{p.description}</p>
                  </Card>
                ))}
              </div>
            </div>
          </section>
        </FadeIn>

        {/* What you get */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8">
            <div className="max-w-4xl mx-auto">
              <h2 className="text-3xl sm:text-4xl font-bold mb-12 text-center">
                What you get
              </h2>
              <div className="space-y-4">
                {deliverables.map((d) => (
                  <div
                    key={d}
                    className="flex items-start gap-3 p-4 rounded-lg border border-border bg-surface/30"
                  >
                    <CheckCircle2 className="w-5 h-5 text-secondary shrink-0 mt-0.5" />
                    <span className="text-text-secondary">{d}</span>
                  </div>
                ))}
              </div>
            </div>
          </section>
        </FadeIn>

        {/* The method */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8 bg-surface-elevated">
            <div className="max-w-4xl mx-auto">
              <h2 className="text-3xl sm:text-4xl font-bold mb-8 text-center">
                The method, briefly
              </h2>
              <div className="space-y-6 text-text-secondary text-lg leading-relaxed">
                <p>
                  Each agent has a latent capability profile — a vector across
                  the dimensions that matter for your tasks. We measure it
                  through observed outcomes, not vendor claims. The
                  measurements form a comparable capability space across
                  vendors, including open-weight alternatives.
                </p>
                <p>
                  For multi-agent pipelines, we apply Shapley value
                  decomposition: a mathematically principled way to attribute
                  marginal contribution per agent. This is the same technique
                  the Nobel-winning game theory uses to allocate value
                  fairly across coalitions; we apply it to your AI pipeline so
                  you can see which agents earn their cost.
                </p>
                <p>
                  Privacy stays intact throughout. Where cross-vendor
                  comparison would otherwise require exposing prompts or
                  outputs, we use quantized Johnson-Lindenstrauss projections
                  so that vendors compare on shape, not content.{" "}
                  <Link
                    href="/research"
                    className="text-primary hover:underline"
                  >
                    Read more in our research →
                  </Link>
                </p>
              </div>
            </div>
          </section>
        </FadeIn>

        {/* Phases */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8">
            <div className="max-w-7xl mx-auto">
              <div className="text-center mb-16">
                <h2 className="text-3xl sm:text-4xl font-bold mb-4">
                  How the engagement runs
                </h2>
              </div>
              <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-8">
                {phases.map((p) => (
                  <div key={p.step} className="text-center">
                    <div className="inline-flex items-center justify-center w-16 h-16 rounded-full bg-primary/10 text-primary mb-6">
                      <p.icon className="w-7 h-7" />
                    </div>
                    <div className="text-sm font-mono text-primary mb-2">
                      {p.step.toUpperCase()}
                    </div>
                    <h3 className="text-xl font-semibold mb-2">{p.title}</h3>
                    <p className="text-text-secondary text-sm">
                      {p.description}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          </section>
        </FadeIn>

        {/* Tiers */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8 bg-surface-elevated">
            <div className="max-w-7xl mx-auto">
              <h2 className="text-3xl sm:text-4xl font-bold mb-12 text-center">
                Scope &amp; pricing
              </h2>
              <div className="grid md:grid-cols-3 gap-8">
                {tiers.map((tier) => (
                  <Card
                    key={tier.name}
                    glow={tier.popular}
                    className={`p-8 flex flex-col ${
                      tier.popular ? "border-primary/50 relative" : ""
                    }`}
                  >
                    {tier.popular && (
                      <div className="absolute -top-3 left-1/2 -translate-x-1/2">
                        <span className="px-4 py-1 text-xs font-medium rounded-full bg-primary text-white">
                          Most Common
                        </span>
                      </div>
                    )}
                    <h3 className="text-xl font-bold mb-2">{tier.name}</h3>
                    <div className="mb-1">
                      <span className="text-4xl font-bold">{tier.price}</span>
                    </div>
                    <div className="flex items-center gap-2 text-text-muted text-sm mb-4">
                      <Clock className="w-4 h-4" />
                      {tier.timeline}
                    </div>
                    <p className="text-text-secondary text-sm mb-6">
                      {tier.scope}
                    </p>
                    <ul className="space-y-3 mb-8 flex-1">
                      {tier.features.map((f) => (
                        <li
                          key={f}
                          className="flex items-start gap-2 text-sm text-text-secondary"
                        >
                          <CheckCircle2 className="w-4 h-4 text-secondary shrink-0 mt-0.5" />
                          {f}
                        </li>
                      ))}
                    </ul>
                    <Link
                      href={`/contact?audience=enterprise&offer=capability-audit&tier=${tier.name.toLowerCase()}`}
                    >
                      <Button
                        variant={tier.popular ? "primary" : "outline"}
                        className="w-full"
                      >
                        Discuss this scope{" "}
                        <ArrowRight className="w-4 h-4 ml-2" />
                      </Button>
                    </Link>
                  </Card>
                ))}
              </div>
            </div>
          </section>
        </FadeIn>

        {/* FAQ */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8">
            <div className="max-w-3xl mx-auto">
              <h2 className="text-3xl font-bold mb-12 text-center">
                Frequently asked questions
              </h2>
              <div className="space-y-6">
                {faqs.map((faq) => (
                  <div
                    key={faq.q}
                    className="p-6 rounded-lg border border-border bg-surface/30"
                  >
                    <h3 className="font-semibold mb-2">{faq.q}</h3>
                    <p className="text-text-secondary text-sm">{faq.a}</p>
                  </div>
                ))}
              </div>
            </div>
          </section>
        </FadeIn>

        {/* CTA */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8">
            <div className="max-w-4xl mx-auto text-center">
              <div className="rounded-2xl border border-border bg-gradient-to-b from-primary/5 to-transparent p-12">
                <h2 className="text-3xl sm:text-4xl font-bold mb-4">
                  Find out which agents are earning their cost.
                </h2>
                <p className="text-text-secondary mb-8 max-w-xl mx-auto">
                  30-minute scoping call. We&apos;ll walk through your agent
                  inventory and tell you which tier fits — or whether you need
                  the broader Value Thread Audit first.
                </p>
                <Link href="/contact?audience=enterprise&offer=capability-audit">
                  <Button size="lg">
                    Book a Scoping Call{" "}
                    <ArrowRight className="w-5 h-5 ml-2" />
                  </Button>
                </Link>
              </div>
            </div>
          </section>
        </FadeIn>
      </main>
      <Footer />
    </>
  );
}
