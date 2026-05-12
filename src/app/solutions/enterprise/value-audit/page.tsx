import type { Metadata } from "next";
import Link from "next/link";
import {
  Search,
  BarChart3,
  Map,
  ShieldCheck,
  ArrowRight,
  CheckCircle2,
  Clock,
  FileText,
  Lock,
  Target,
  AlertCircle,
  Layers,
} from "lucide-react";
import Navbar from "@/components/layout/Navbar";
import Footer from "@/components/layout/Footer";
import Card from "@/components/ui/Card";
import Button from "@/components/ui/Button";
import FadeIn from "@/components/marketing/FadeIn";
import JsonLd from "@/components/seo/JsonLd";

const TITLE = "AI Value Thread Audit for Enterprises";
const DESCRIPTION =
  "A 3–4 week fixed-scope audit that maps your data, BI, and AI spend to a value chain. Output: gap analysis, attribution map, and 90-day plan. $15–40K, three tiers.";
const PATH = "/solutions/enterprise/value-audit";

export const metadata: Metadata = {
  title: TITLE,
  description: DESCRIPTION,
  alternates: { canonical: PATH },
  openGraph: { title: TITLE, description: DESCRIPTION, type: "website", url: PATH },
};

const serviceSchema = {
  "@context": "https://schema.org",
  "@type": "ProfessionalService",
  name: "AI Value Thread Audit",
  serviceType: "Enterprise AI value audit and consulting",
  provider: { "@type": "Organization", name: "sorqua", url: "https://sorqua.com" },
  areaServed: "Worldwide",
  description: DESCRIPTION,
  knowsAbout: [
    "AI spend optimization",
    "data asset valuation",
    "AI ROI measurement",
    "differential privacy",
    "homomorphic encryption",
    "federated learning",
    "AI attribution",
    "Shapley value decomposition",
    "enterprise data governance",
    "open-weight LLM deployment",
  ],
  offers: {
    "@type": "Offer",
    priceCurrency: "USD",
    priceSpecification: {
      "@type": "PriceSpecification",
      minPrice: 15000,
      maxPrice: 40000,
      priceCurrency: "USD",
    },
    availability: "https://schema.org/InStock",
  },
};

const faqs = [
  {
    q: "What exactly is an AI value thread audit?",
    a: "A 3–4 week engagement that traces your existing data infrastructure → BI tooling → AI experiments → business outcomes, identifying where value is being created, where it's leaking, and where attribution is missing. The output is a value map, a gap analysis, and a prioritized 90-day plan you can execute with or without us.",
  },
  {
    q: "Who is this for?",
    a: "Mid-market and enterprise organizations that have spent meaningful dollars on data infrastructure, BI tools, and AI experiments — typically $500K+ in annual AI/data tooling spend — but cannot confidently answer: which of those dollars produced measurable business outcomes? PE-backed portfolio companies are a particularly good fit.",
  },
  {
    q: "How is this different from a McKinsey or BCG engagement?",
    a: "Three differences: (1) Fixed scope, fixed price, 3–4 weeks — not a six-month strategy deck. (2) Delivered by senior practitioners, not junior associates. (3) We map to specific privacy-enhancing technologies (differential privacy, homomorphic encryption, federated learning, secure enclaves) where they actually reduce your data risk, rather than vague 'governance frameworks.'",
  },
  {
    q: "What happens to our data during the audit?",
    a: "Your data does not leave your environment. We operate under your existing access controls; if needed, we work with synthetic or differentially-private projections of sensitive datasets. The audit produces a value map of your AI/BI/data spend, not a copy of your data.",
  },
  {
    q: "Do we need agents deployed to engage you?",
    a: "No. The value thread audit is the upstream offering — it works whether you have zero agents, dozens of LLM-based workflows, or a mix of BI and predictive ML. If you already have agents in production and need vendor-by-vendor evaluation, our AI Agent Capability Audit is the natural follow-on.",
  },
  {
    q: "What if our biggest issue is privacy or regulatory exposure rather than ROI?",
    a: "The audit explicitly evaluates privacy-enhancing technology fit (PET) — when differential privacy, homomorphic encryption, federated learning, or secure enclaves would let you unlock data assets that are currently off-limits. This is a core differentiator: most consulting firms don't have hands-on PET expertise.",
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
      name: "Value Thread Audit",
      item: `https://sorqua.com${PATH}`,
    },
  ],
};

const pains = [
  {
    icon: AlertCircle,
    title: "You can't trace which dollar produced which dollar.",
    description:
      "Data platform, BI suite, AI tooling, three pilots — and no shared way to attribute outcome value to specific investments. Each tool's vendor reports its own ROI; nobody reports the system's.",
  },
  {
    icon: Layers,
    title: "Your data is rich, your BI is shallow, your AI is stuck in pilot.",
    description:
      "You have the raw asset and the dashboards. The AI initiatives keep stalling on data shape, semantic gaps, or privacy guardrails that nobody fully understands.",
  },
  {
    icon: Lock,
    title: "Privacy and regulatory exposure is blocking real workloads.",
    description:
      "There are use cases you cannot ship because of where the data lives, what it contains, or which jurisdictions it touches. Counsel says no; nobody has offered a technical alternative.",
  },
];

const deliverables = [
  "Value-chain map: data sources → BI surfaces → AI workloads → business outcomes, with confidence intervals on each arrow",
  "AI/BI/data spend attribution: which line items produced which measurable outcomes",
  "Privacy-enhancing tech (PET) fit analysis: where DP, FHE, MPC, federated learning, or secure enclaves would unlock blocked workloads",
  "Open-weight model deployment options for your specific data and infrastructure",
  "Gap analysis prioritized by business impact and effort",
  "90-day plan with named owners, milestones, and acceptance criteria",
  "Executive read-out deck for your board or sponsor",
];

const weeks = [
  {
    step: "Week 1",
    icon: Search,
    title: "Scoping & discovery",
    description:
      "Stakeholder interviews, inventory of data platforms, BI tools, AI projects in flight, and current spend lines. Establish what 'value' means in your context — top-line, cost, risk, time-to-decision.",
  },
  {
    step: "Weeks 2–3",
    icon: Map,
    title: "Value-chain mapping & PET analysis",
    description:
      "Build the data → BI → AI → outcome map. Identify where attribution exists, where it doesn't, and where privacy-enhancing technology would unlock blocked use cases. Pressure-test with your teams.",
  },
  {
    step: "Week 4",
    icon: FileText,
    title: "Read-out & 90-day plan",
    description:
      "Findings deck, prioritized gap list, 90-day execution plan with owners and milestones. Working session with sponsors to align on next steps — with or without our continued involvement.",
  },
];

const tiers = [
  {
    name: "Compact",
    price: "$15K",
    timeline: "3 weeks",
    scope: "Single business unit, up to 5 data sources, 2 AI initiatives reviewed",
    features: [
      "Value-chain map (scoped)",
      "Gap analysis with top 5 recommendations",
      "90-day plan",
      "Executive read-out",
    ],
  },
  {
    name: "Standard",
    price: "$25K",
    timeline: "4 weeks",
    scope: "Multi-BU, up to 15 data sources, 5 AI initiatives reviewed",
    features: [
      "Full value-chain map with attribution analysis",
      "PET fit analysis across blocked use cases",
      "Gap analysis with prioritized roadmap",
      "90-day plan and quarterly milestones",
      "Two read-out sessions (sponsor + board)",
    ],
    popular: true,
  },
  {
    name: "Enterprise",
    price: "$40K",
    timeline: "4 weeks + 2 implementation",
    scope: "Org-wide, unlimited data sources, full AI portfolio review",
    features: [
      "Everything in Standard",
      "Privacy-enhancing tech proof-of-concept for one blocked workload",
      "Open-weight model deployment recommendation with sizing",
      "Two implementation weeks (paired with your team)",
      "30 days of post-engagement Slack/email support",
    ],
  },
];

export default function ValueAuditPage() {
  return (
    <>
      <JsonLd data={[serviceSchema, faqSchema, breadcrumbSchema]} />
      <Navbar />
      <main className="min-h-screen pt-24">
        {/* Hero */}
        <section className="py-20 px-4 sm:px-6 lg:px-8">
          <div className="max-w-4xl mx-auto text-center">
            <h2 className="text-sm sm:text-base font-mono uppercase tracking-widest text-primary mb-6">
              Value Thread Audit · 3–4 Weeks · $15–40K
            </h2>
            <h1 className="text-4xl sm:text-5xl font-bold tracking-tight mb-6">
              Find the value thread in your{" "}
              <span className="gradient-text">data, BI, and AI spend.</span>
            </h1>
            <p className="text-xl text-text-secondary max-w-3xl mx-auto mb-10">
              You&apos;ve invested in data infrastructure, BI tooling, and AI
              experiments. You can&apos;t say with confidence what each dollar
              produced. We map the entire value chain — what you have, what
              it&apos;s worth, where it leaks — and hand you a 90-day plan to
              fix the gaps.
            </p>
            <Link href="/contact?audience=enterprise&offer=value-audit">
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
                  Three patterns we keep finding
                </h2>
                <p className="text-text-secondary max-w-2xl mx-auto text-lg">
                  If two of these sound familiar, the audit will likely pay for
                  itself in the first redirected line item.
                </p>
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

        {/* Process */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8 bg-surface-elevated">
            <div className="max-w-7xl mx-auto">
              <div className="text-center mb-16">
                <h2 className="text-3xl sm:text-4xl font-bold mb-4">
                  How the engagement runs
                </h2>
                <p className="text-text-secondary max-w-2xl mx-auto text-lg">
                  Fixed scope, fixed timeline, fixed price. No scope creep
                  built in.
                </p>
              </div>
              <div className="grid md:grid-cols-3 gap-8">
                {weeks.map((w) => (
                  <div key={w.step} className="text-center">
                    <div className="inline-flex items-center justify-center w-16 h-16 rounded-full bg-primary/10 text-primary mb-6">
                      <w.icon className="w-7 h-7" />
                    </div>
                    <div className="text-sm font-mono text-primary mb-2">
                      {w.step.toUpperCase()}
                    </div>
                    <h3 className="text-xl font-semibold mb-2">{w.title}</h3>
                    <p className="text-text-secondary">{w.description}</p>
                  </div>
                ))}
              </div>
            </div>
          </section>
        </FadeIn>

        {/* Tiers */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8">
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
                      href={`/contact?audience=enterprise&offer=value-audit&tier=${tier.name.toLowerCase()}`}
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

        {/* What's different */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8 bg-surface-elevated">
            <div className="max-w-4xl mx-auto">
              <h2 className="text-3xl sm:text-4xl font-bold mb-8 text-center">
                What&apos;s different about this audit
              </h2>
              <div className="space-y-6 text-text-secondary text-lg leading-relaxed">
                <p>
                  Most AI consulting work either (a) maps to a generic
                  &ldquo;maturity model&rdquo; with the same advice for every
                  client, or (b) sells you the consulting firm&apos;s
                  preferred vendor stack. Neither tells you which dollar you
                  already spent produced which dollar of outcome.
                </p>
                <p>
                  We work backwards from outcomes. Where attribution is
                  missing, we say so explicitly. Where privacy or regulatory
                  exposure is the actual blocker, we recommend the specific
                  privacy-enhancing technology (differential privacy,
                  homomorphic encryption, federated learning, secure enclaves,
                  zero-knowledge proofs) that unlocks the workload — not a
                  vague &ldquo;governance framework.&rdquo;
                </p>
                <p>
                  And we don&apos;t sell you anyone else&apos;s software. The
                  engagement ends with a plan your team can execute, on
                  infrastructure you already own, with open-weight models you
                  control.
                </p>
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
                  Find your value thread.
                </h2>
                <p className="text-text-secondary mb-8 max-w-xl mx-auto">
                  30-minute scoping call. We&apos;ll walk through your current
                  data/BI/AI footprint and tell you which tier fits — or that
                  the audit isn&apos;t the right next step.
                </p>
                <Link href="/contact?audience=enterprise&offer=value-audit">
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
