import type { Metadata } from "next";
import Image from "next/image";
import Link from "next/link";
import {
  ArrowRight,
  BarChart3,
  Layers,
  Zap,
  Target,
  TrendingUp,
} from "lucide-react";
import Navbar from "@/components/layout/Navbar";
import Footer from "@/components/layout/Footer";
import Card from "@/components/ui/Card";
import Button from "@/components/ui/Button";
import FadeIn from "@/components/marketing/FadeIn";
import FlipCard from "@/components/marketing/FlipCard";

export const metadata: Metadata = {
  alternates: { canonical: "/" },
  description:
    "Enterprise AI consulting that finds the value thread across your data, BI, and AI spend. Open-weight models on infrastructure you own, privacy-enhancing tech where it counts, and provable attribution end-to-end.",
};

export default function HomePage() {
  return (
    <>
      <Navbar />
      <main className="min-h-screen">
        {/* Hero */}
        <section className="relative pt-32 pb-20 px-4 sm:px-6 lg:px-8">
          <div className="absolute inset-0 bg-gradient-to-b from-primary/5 to-transparent pointer-events-none" />
          {/* Logo watermark: fixed to viewport, behind hero text. The opaque
              wrapper below the hero scrolls over this as the user scrolls. */}
          <div
            aria-hidden
            className="fixed left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2 pointer-events-none opacity-[0.3] z-0"
          >
            <Image src="/sorqua-logo.svg" alt="" width={760} height={760} priority={false} />
          </div>
          <div className="max-w-7xl mx-auto text-center relative z-10">
            <h2 className="text-sm sm:text-base font-mono uppercase tracking-widest text-primary mb-6">
              Go Beyond Artificial
            </h2>
            <h1 className="text-4xl sm:text-5xl lg:text-7xl font-bold tracking-tight mb-6">
              Make Your Intelligence <span className="text-primary">Real</span>
            </h1>
            <p className="text-lg sm:text-2xl text-text-secondary max-w-3xl mx-auto mb-4">
              <span className="block sm:inline">Connecting value across data, BI, and AI.</span>
              <br className="hidden sm:inline" />
              <span className="block sm:inline">On your Infrastructure.</span>
              <br className="hidden sm:inline" />
              <span className="block sm:inline">With models you control.</span>
            </p>
            <div className="mb-10" />
            <Link href="/contact">
              <Button size="lg">
                Schedule a Consultation <ArrowRight className="w-5 h-5 ml-2" />
              </Button>
            </Link>
          </div>
        </section>

        {/* Everything after the hero gets a semi-transparent z-stacked container
            so the fixed hero logo watermark peeks through subtly. */}
        <div className="relative z-10 bg-background/80">
        {/* Credibility */}
        <FadeIn>
          <section className="py-12 border-y border-border">
            <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
              <p className="text-center text-sm text-text-muted">
                WE HAVE HELPED ORGANIZATIONS AT EVERY STAGE OF THE INTELLIGENCE JOURNEY
                <br />
                FROM FIRST STEPS, TO OPTIMIZATION AT SCALE, AS WELL AS THOSE MANAGING PORTFOLIOS ACROSS THEM
              </p>
            </div>
          </section>
        </FadeIn>

        {/* The Problem */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8">
            <div className="max-w-7xl mx-auto">
              <div className="text-center mb-16">
                <h2 className="text-3xl sm:text-4xl font-bold mb-4">
                  Tech initiatives fail when you skip the <span className="gradient-text">intelligence foundations.</span>
                </h2>
                <p className="text-text-secondary max-w-2xl mx-auto text-lg">
                  AI, automation, and operational intelligence all depend on the same thing:
                  data infrastructure that actually works.
                </p>
              </div>
              <div className="grid md:grid-cols-3 gap-8">
                <FlipCard
                  icon="Database"
                  title="Fragmented"
                  description="Critical data is spread across dozens of systems with no unified view. Your AI sees pieces, not the picture."
                  flippedIcon="Link2"
                  flippedTitle="Integrated"
                  flippedDescription="A unified data layer that gives every model and every team the same complete picture — no reconciliation, no guesswork, no shadow copies."
                />
                <FlipCard
                  icon="Layers"
                  title="Ungoverned"
                  description="No lineage, no quality controls, no clear ownership. Every AI output inherits the uncertainty of its inputs."
                  flippedIcon="ShieldCheck"
                  flippedTitle="Governed and Auditable"
                  flippedDescription="Full lineage, clear ownership, and quality controls at every stage. When the model is wrong, you can trace exactly why — and prove exactly what went right."
                />
                <FlipCard
                  icon="Bot"
                  title="Not AI-Ready"
                  description="Data built for reports and dashboards doesn't serve ML pipelines. The shape is wrong, the semantics are missing, and the freshness isn't there."
                  flippedIcon="Sparkles"
                  flippedTitle="Delivering Value"
                  flippedDescription="Infrastructure built for intelligence workloads — right shape, right semantics, right freshness. Models that ship to production and stay there."
                />
              </div>
            </div>
          </section>
        </FadeIn>

        {/* What We Do */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8 bg-surface-elevated">
            <div className="max-w-7xl mx-auto">
              <div className="text-center mb-16">
                <h2 className="text-3xl sm:text-4xl font-bold mb-4">
                  From data foundations to <span className="gradient-text">AI in production.</span>
                </h2>
                <p className="text-text-secondary max-w-2xl mx-auto text-lg">
                  A platform approach to tech enablement — not a one-off consulting engagement.
                </p>
              </div>
              <div className="grid md:grid-cols-3 gap-8">
                {[
                  {
                    step: "01",
                    icon: BarChart3,
                    title: "Assess",
                    description:
                      "Rapid diagnostic of data maturity across your organization. Where are the gaps, what's the cost of inaction, and where does AI create the most value fastest?",
                    color: "text-primary",
                  },
                  {
                    step: "02",
                    icon: Target,
                    title: "Architect",
                    description:
                      "Design the data and AI infrastructure each organization company needs — governance, pipelines, semantic layers, and the integration patterns that make AI workloads production-grade.",
                    color: "text-secondary",
                  },
                  {
                    step: "03",
                    icon: Zap,
                    title: "Accelerate",
                    description:
                      "Deploy AI, build internal capability, and get out of the way. Your teams own the systems we build — our success metric is that you don't need us anymore.",
                    color: "text-primary-light",
                  },
                ].map((item) => (
                  <div key={item.step} className="text-center">
                    <div className={`inline-flex items-center justify-center w-16 h-16 rounded-full bg-primary/10 ${item.color} mb-6`}>
                      <item.icon className="w-7 h-7" />
                    </div>
                    <div className="text-sm font-mono text-primary mb-2">
                      STEP {item.step}
                    </div>
                    <h3 className="text-xl font-semibold mb-2">{item.title}</h3>
                    <p className="text-text-secondary">{item.description}</p>
                  </div>
                ))}
              </div>
            </div>
          </section>
        </FadeIn>

        {/* Why Us / PE-VC specific */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8">
            <div className="max-w-7xl mx-auto">
              <div className="text-center mb-16">
                <h2 className="text-3xl sm:text-4xl font-bold mb-4">
                  Built for <span className="gradient-text">organization-scale</span> impact
                </h2>
                <p className="text-text-secondary max-w-2xl mx-auto text-lg">
                  Three models for getting AI into your organization. Only one
                  leaves you independent.
                </p>
              </div>
              <div className="grid md:grid-cols-3 gap-8">
                <Card className="p-8">
                  <h3 className="text-xl font-semibold mb-4">Big consulting</h3>
                  <ul className="space-y-3">
                    {[
                      "Six-figure SOWs per organization company",
                      "Junior associates executing senior decks",
                      "Knowledge walks out when the engagement ends",
                      "Months to first measurable outcome",
                    ].map((item) => (
                      <li key={item} className="flex items-start gap-3 text-text-muted">
                        <span className="text-text-muted shrink-0 mt-0.5">—</span>
                        {item}
                      </li>
                    ))}
                  </ul>
                </Card>
                <Card className="p-8">
                  <h3 className="text-xl font-semibold mb-4">Mega-scale AI vendors</h3>
                  <ul className="space-y-3">
                    {[
                      "Optimized to sell API seats, not your outcomes",
                      "Your data flows through their infrastructure",
                      "Vendor lock-in by design — switching costs compound",
                      "No help with the data foundations AI requires",
                    ].map((item) => (
                      <li key={item} className="flex items-start gap-3 text-text-muted">
                        <span className="text-text-muted shrink-0 mt-0.5">—</span>
                        {item}
                      </li>
                    ))}
                  </ul>
                </Card>
                <Card className="p-8 border-primary/30">
                  <h3 className="text-xl font-semibold mb-4">
                    The <span className="text-primary">sorqua</span> model
                  </h3>
                  <ul className="space-y-3">
                    {[
                      "Open-weight models on your cloud or on-prem infra",
                      "Your data never leaves your environment",
                      "Reusable patterns that compound across the organization",
                      "Your teams end up tech-enabled, not dependent on ours",
                    ].map((item) => (
                      <li key={item} className="flex items-start gap-3 text-text-secondary">
                        <TrendingUp className="w-5 h-5 text-secondary shrink-0 mt-0.5" />
                        {item}
                      </li>
                    ))}
                  </ul>
                </Card>
              </div>
            </div>
          </section>
        </FadeIn>

        {/* Stats */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8 bg-surface-elevated">
            <div className="max-w-7xl mx-auto">
              <div className="text-center mb-16">
                <h2 className="text-3xl sm:text-4xl font-bold mb-4">
                  The tech enablement <span className="gradient-text">gap</span>
                </h2>
              </div>
              <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-6">
                {[
                  {
                    stat: "73%",
                    description: "of enterprise AI projects never make it to production",
                    source: "Gartner 2024",
                  },
                  {
                    stat: "5×",
                    description: "more time spent preparing data than building models",
                    source: "Anaconda State of DS 2024",
                  },
                  {
                    stat: "$12.9M",
                    description: "annual cost to organizations from poor data quality",
                    source: "Gartner",
                  },
                  {
                    stat: "82%",
                    description: "of PE firms say data and AI are top value creation priorities",
                    source: "Bain PE Report 2024",
                  },
                ].map((item) => (
                  <Card key={item.stat} className="text-center p-6">
                    <p className="text-4xl sm:text-5xl font-bold text-primary mb-3">
                      {item.stat}
                    </p>
                    <p className="text-text-secondary text-sm leading-relaxed">
                      {item.description}
                    </p>
                    {item.source && (
                      <p className="text-text-muted text-xs mt-2">{item.source}</p>
                    )}
                  </Card>
                ))}
              </div>
            </div>
          </section>
        </FadeIn>

        {/* Final CTA */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8">
            <div className="max-w-4xl mx-auto text-center">
              <div className="rounded-2xl border border-border bg-gradient-to-b from-primary/5 to-transparent p-12">
                <h2 className="text-3xl sm:text-4xl font-bold mb-4">
                  Let&apos;s talk about your organization&apos;s data.
                </h2>
                <p className="text-text-secondary mb-8 max-w-xl mx-auto">
                  30-minute diagnostic call. No pitch deck — just an honest assessment
                  of where AI can move the needle for you.
                </p>
                <Link href="/contact">
                  <Button size="lg">
                    Schedule a Consultation <ArrowRight className="w-5 h-5 ml-2" />
                  </Button>
                </Link>
              </div>
            </div>
          </section>
        </FadeIn>
        </div>
      </main>
      <Footer />
    </>
  );
}
