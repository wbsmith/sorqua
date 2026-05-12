import type { Metadata } from "next";
import Link from "next/link";
import {
  Shield,
  Database,
  Fingerprint,
  Bell,
  Trash2,
  FileCheck,
  ArrowRight,
  CheckCircle2,
} from "lucide-react";
import Navbar from "@/components/layout/Navbar";
import Footer from "@/components/layout/Footer";
import Card from "@/components/ui/Card";
import Button from "@/components/ui/Button";
import FadeIn from "@/components/marketing/FadeIn";

export const metadata: Metadata = {
  title: "Solutions for Individuals",
  description:
    "Stop giving away your personal information for free. Monitor your digital footprint, manage consent, and protect your identity.",
};

const features = [
  {
    icon: Database,
    title: "Data Inventory",
    description:
      "See every company that holds your data, what they have, and when they collected it. One dashboard for your entire digital footprint.",
  },
  {
    icon: Fingerprint,
    title: "Identity Protection",
    description:
      "Real-time monitoring for identity theft, data breaches, and unauthorized access. Get alerted the moment something suspicious happens.",
  },
  {
    icon: FileCheck,
    title: "Consent Management",
    description:
      "Review and revoke consent grants across all your services. Know exactly what you've agreed to and take back control at any time.",
  },
  {
    icon: Shield,
    title: "Data Sharing Controls",
    description:
      "Set granular rules for how your data is shared. Approve or deny sharing requests and track every data transfer in real-time.",
  },
  {
    icon: Trash2,
    title: "Right to Delete",
    description:
      "Send GDPR/CCPA deletion requests to any company with one click. We track compliance and follow up automatically.",
  },
  {
    icon: Bell,
    title: "Breach Alerts",
    description:
      "Instant notifications when your data appears in a breach. Actionable steps to secure your accounts and mitigate risk.",
  },
];

const benefits = [
  "Know exactly who has your personal data",
  "Stop unwanted data collection and sharing",
  "Exercise your privacy rights automatically",
  "Get compensated when you choose to share",
  "Monitor your identity around the clock",
  "One dashboard for all your privacy needs",
];

export default function PersonalPage() {
  return (
    <>
      <Navbar />
      <main className="min-h-screen pt-24">
        {/* Hero */}
        <section className="py-20 px-4 sm:px-6 lg:px-8">
          <div className="max-w-4xl mx-auto text-center">
            <h2 className="text-sm sm:text-base font-mono uppercase tracking-widest text-primary mb-6">
              Personal
            </h2>
            <h1 className="text-4xl sm:text-5xl font-bold tracking-tight mb-6">
              Stop giving away your most{" "}
              <span className="gradient-text">valuable asset</span> for free.
            </h1>
            <p className="text-xl text-text-secondary max-w-2xl mx-auto mb-10">
              Your personal information is collected, traded, and monetized by
              hundreds of companies — without your knowledge and without your
              cut. Take back visibility, control, and real value from your
              digital identity.
            </p>
            <Link href="/signup">
              <Button size="lg">
                Get Started Free <ArrowRight className="w-5 h-5 ml-2" />
              </Button>
            </Link>
          </div>
        </section>

        {/* Features Grid */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8 bg-surface-elevated">
            <div className="max-w-7xl mx-auto">
              <h2 className="text-3xl font-bold mb-12 text-center">
                Everything you need to protect your data
              </h2>
              <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-8">
                {features.map((feature) => (
                  <Card key={feature.title} glow>
                    <feature.icon className="w-10 h-10 text-primary mb-4" />
                    <h3 className="text-lg font-semibold mb-2">{feature.title}</h3>
                    <p className="text-text-secondary text-sm">
                      {feature.description}
                    </p>
                  </Card>
                ))}
              </div>
            </div>
          </section>
        </FadeIn>

        {/* Benefits */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8">
            <div className="max-w-4xl mx-auto">
              <h2 className="text-3xl font-bold mb-12 text-center">
                Why people choose sorqua
              </h2>
              <div className="grid sm:grid-cols-2 gap-4">
                {benefits.map((benefit) => (
                  <div
                    key={benefit}
                    className="flex items-start gap-3 p-4 rounded-lg border border-border bg-surface/30"
                  >
                    <CheckCircle2 className="w-5 h-5 text-secondary shrink-0 mt-0.5" />
                    <span className="text-text-secondary">{benefit}</span>
                  </div>
                ))}
              </div>
            </div>
          </section>
        </FadeIn>

        {/* CTA */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8 bg-surface-elevated">
            <div className="max-w-4xl mx-auto text-center">
              <div className="rounded-2xl border border-border bg-gradient-to-b from-primary/5 to-transparent p-12">
                <h2 className="text-3xl sm:text-4xl font-bold mb-4">
                  See your data exposure in 30 seconds.
                </h2>
                <p className="text-text-secondary mb-8 max-w-xl mx-auto">
                  Create your free account and find out which breaches you&apos;ve
                  been part of and who has your data.
                </p>
                <Link href="/signup">
                  <Button size="lg">
                    Create Free Account{" "}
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
