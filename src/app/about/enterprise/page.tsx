import type { Metadata } from "next";
import Link from "next/link";
import { ArrowRight, Database, Lock, Cpu, Users } from "lucide-react";
import Navbar from "@/components/layout/Navbar";
import Footer from "@/components/layout/Footer";
import Card from "@/components/ui/Card";
import Button from "@/components/ui/Button";
import FadeIn from "@/components/marketing/FadeIn";
import JsonLd from "@/components/seo/JsonLd";

export const metadata: Metadata = {
  title: "About — Enterprise",
  description:
    "sorqua helps enterprises manage and value their data assets, deploy open-weight models on infrastructure they own, apply privacy-enhancing technology where it counts, and deliver AI initiatives with provable attribution.",
  alternates: { canonical: "/about/enterprise" },
};

const serviceSchema = {
  "@context": "https://schema.org",
  "@type": "ProfessionalService",
  name: "sorqua — Enterprise AI consulting",
  serviceType:
    "Enterprise AI consulting, value audits, capability attribution, privacy-enhancing tech implementation",
  provider: {
    "@type": "Organization",
    name: "sorqua",
    url: "https://sorqua.com",
  },
  areaServed: "Worldwide",
  description:
    "Consulting for enterprises and PE-backed portfolio companies seeking to find the value thread in their data, BI, and AI spend. Open-weight models on infrastructure you own, privacy-enhancing tech where it counts, and provable attribution end-to-end.",
  knowsAbout: [
    "data asset valuation",
    "AI spend optimization",
    "open-weight LLM deployment",
    "differential privacy",
    "homomorphic encryption",
    "federated learning",
    "secure enclaves",
    "zero-knowledge proofs",
    "Shapley value attribution",
    "AI agent capability audit",
    "AI governance",
    "model risk management",
  ],
};

const phases = [
  {
    icon: Database,
    title: "Manage and value your data assets",
    description:
      "Most enterprises know their data has value but can't quantify it. We assess what you have, how it's governed, and what it's actually worth — then build the infrastructure to treat it as the strategic asset it is. Without this, every intelligence initiative is guessing.",
  },
  {
    icon: Lock,
    title: "Run models on your infrastructure",
    description:
      "Your data shouldn't leave your environment to become useful. We deploy open-weight models on your cloud or on-prem infrastructure — no API dependencies, no vendor lock-in, and no security trade-offs. Your models, your data, your control.",
  },
  {
    icon: Cpu,
    title: "Close the gap between AI spend and AI value",
    description:
      "Enterprises are spending more on intelligence tooling every quarter, but most can't tie that spend to measurable outcomes. We connect the investment to the return — mapping which initiatives are delivering, which are stalled on bad data, and where the next dollar creates the most value.",
  },
  {
    icon: Users,
    title: "Build internal capability that lasts",
    description:
      "We don't build dependencies. Your teams end the engagement understanding their data, operating their models, and extending both without calling us. Our success metric is that you don't need us anymore.",
  },
];

export default function AboutEnterprisePage() {
  return (
    <>
      <JsonLd data={serviceSchema} />
      <Navbar />
      <main className="min-h-screen pt-24">
        {/* Hero */}
        <section className="py-20 px-4 sm:px-6 lg:px-8">
          <div className="max-w-4xl mx-auto text-center">
            <h1 className="text-4xl sm:text-5xl font-bold tracking-tight mb-6">
              Connecting Tech Initiatives to{" "}
              <span className="gradient-text">Measurable Value</span>
            </h1>
            <p className="text-xl text-text-secondary max-w-3xl mx-auto">
              We help enterprises turn data into a valued asset, extracting 
              intelligence on infrastructure they control, with robust
              frameworks deployed to measure the value of these efforts.
            </p>
          </div>
        </section>

        {/* The problem */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8 bg-surface-elevated">
            <div className="max-w-4xl mx-auto">
              <h2 className="text-3xl font-bold mb-8 text-center">
                The problem we see
              </h2>
              <div className="space-y-6 text-text-secondary text-lg leading-relaxed">
                <p>
                  Enterprise intelligence spending is accelerating, but the
                  return isn&apos;t keeping up. Most organizations can&apos;t
                  answer basic questions: What is our data actually worth? Which
                  AI initiatives are delivering? Where is sensitive data flowing
                  when we use third-party models?
                </p>
                <p>
                  The mega-scale AI vendors want to sell you API seats and pull
                  your data into their infrastructure. The big consulting shops
                  will sell you a transformation roadmap and staff it with
                  junior associates. Neither solves the foundational problem:
                  your data isn&apos;t managed as an asset, your models
                  aren&apos;t running where security demands, and your spend
                  isn&apos;t tied to measurable value.
                </p>
                <p>
                  The gap isn&apos;t ambition — it&apos;s the practical work of
                  building intelligence infrastructure that is governed,
                  private, and accountable to outcomes.
                </p>
              </div>
            </div>
          </section>
        </FadeIn>

        {/* How we work */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8">
            <div className="max-w-7xl mx-auto">
              <div className="text-center mb-16">
                <h2 className="text-3xl sm:text-4xl font-bold mb-4">
                  How We <span className="gradient-text">Work</span>
                </h2>
                <p className="text-text-secondary max-w-2xl mx-auto text-lg">
                  Four phases, each designed to make the next one faster —
                  and to leave you less dependent on us.
                </p>
              </div>
              <div className="grid md:grid-cols-2 gap-8">
                {phases.map((phase, i) => (
                  <Card key={phase.title} glow className="p-8">
                    <div className="flex items-start gap-4">
                      <div className="inline-flex items-center justify-center w-12 h-12 rounded-full bg-primary/10 text-primary shrink-0">
                        <phase.icon className="w-6 h-6" />
                      </div>
                      <div>
                        <div className="text-sm font-mono text-primary mb-1">
                          PHASE {String(i + 1).padStart(2, "0")}
                        </div>
                        <h3 className="text-xl font-semibold mb-2">{phase.title}</h3>
                        <p className="text-text-secondary">{phase.description}</p>
                      </div>
                    </div>
                  </Card>
                ))}
              </div>
            </div>
          </section>
        </FadeIn>

        {/* Who we are */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8 bg-surface-elevated">
            <div className="max-w-4xl mx-auto">
              <h2 className="text-3xl font-bold mb-8 text-center">Who We Are</h2>
              <div className="space-y-6 text-text-secondary text-lg leading-relaxed">
                <p>
                  We&apos;re a small team of senior engineers and data architects
                  who have built and operated data infrastructure at enterprise
                  scale. We&apos;ve seen what works and what doesn&apos;t — and
                  we&apos;ve seen how much time and money gets wasted when
                  companies skip the foundations.
                </p>
                <p>
                  We started sorqua because we kept seeing the same pattern:
                  smart organizations with real data, unable to use it because
                  nobody had done the boring, critical work of making it usable.
                  We do that work — and we do it in a way that builds your
                  team&apos;s capability, not our billable hours.
                </p>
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
                  Let&apos;s Talk About Your Intelligence Goals
                </h2>
                <p className="text-text-secondary mb-8 max-w-xl mx-auto">
                  30-minute call. No pitch deck — just an honest conversation
                  about where your data and AI spend can deliver more.
                </p>
                <Link href="/contact?audience=enterprise">
                  <Button size="lg">
                    Schedule a Consultation <ArrowRight className="w-5 h-5 ml-2" />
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
