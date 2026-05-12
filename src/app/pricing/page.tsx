"use client";

import { useState } from "react";
import Link from "next/link";
import { CheckCircle2, ArrowRight } from "lucide-react";
import Navbar from "@/components/layout/Navbar";
import Footer from "@/components/layout/Footer";
import Card from "@/components/ui/Card";
import Button from "@/components/ui/Button";
import FadeIn from "@/components/marketing/FadeIn";

const individualPlans = [
  {
    name: "Free",
    price: "$0",
    period: "forever",
    description: "Get started with basic data protection",
    features: [
      "Data footprint scan",
      "Up to 5 connected services",
      "Basic breach alerts",
      "Monthly privacy report",
      "Community support",
    ],
    cta: "Get Started",
    variant: "outline" as const,
  },
  {
    name: "Pro",
    price: "$9",
    period: "/month",
    description: "Full protection for privacy-conscious individuals",
    features: [
      "Everything in Free",
      "Unlimited connected services",
      "Real-time breach alerts",
      "Automated deletion requests",
      "Consent management dashboard",
      "Identity theft monitoring",
      "Priority support",
    ],
    cta: "Start Pro",
    variant: "primary" as const,
    popular: true,
  },
  {
    name: "Family",
    price: "$19",
    period: "/month",
    description: "Protect your entire household",
    features: [
      "Everything in Pro",
      "Up to 5 family members",
      "Family privacy dashboard",
      "Child identity protection",
      "Shared breach monitoring",
      "Dedicated support",
    ],
    cta: "Start Family",
    variant: "outline" as const,
  },
];

const enterprisePlans = [
  {
    name: "Starter",
    price: "$499",
    period: "/month",
    description: "For growing companies getting started with compliance",
    features: [
      "Up to 10,000 data subjects",
      "GDPR & CCPA compliance tools",
      "Basic consent management",
      "Audit logging",
      "Email support",
    ],
    cta: "Get Started",
    variant: "outline" as const,
  },
  {
    name: "Business",
    price: "$1,499",
    period: "/month",
    description: "Advanced compliance and data operations",
    features: [
      "Up to 100,000 data subjects",
      "Full regulatory compliance suite",
      "Data sharing agreements",
      "Identity verification",
      "API access",
      "Analytics dashboard",
      "Priority support",
    ],
    cta: "Start Business",
    variant: "primary" as const,
    popular: true,
  },
  {
    name: "Enterprise",
    price: "Custom",
    period: "",
    description: "For large organizations with custom needs",
    features: [
      "Unlimited data subjects",
      "Custom integrations",
      "Dedicated account manager",
      "On-premise deployment option",
      "Custom SLA",
      "Advanced analytics",
      "24/7 phone support",
    ],
    cta: "Contact Sales",
    variant: "outline" as const,
  },
];

const faqs = [
  {
    q: "Can I switch plans at any time?",
    a: "Yes, you can upgrade or downgrade your plan at any time. Changes take effect at the start of your next billing cycle.",
  },
  {
    q: "Is there a free trial for paid plans?",
    a: "Yes, all paid plans come with a 14-day free trial. No credit card required to start.",
  },
  {
    q: "What payment methods do you accept?",
    a: "We accept all major credit cards, ACH transfers, and wire transfers for enterprise plans.",
  },
  {
    q: "Do you offer discounts for nonprofits?",
    a: "Yes, we offer 50% discounts for qualified nonprofit organizations. Contact us for details.",
  },
  {
    q: "What happens to my data if I cancel?",
    a: "Your data remains yours. Upon cancellation, you can export all your data. We delete it from our servers within 30 days.",
  },
];

export default function PricingPage() {
  const [tab, setTab] = useState<"individual" | "enterprise">("individual");
  const plans = tab === "individual" ? individualPlans : enterprisePlans;

  return (
    <>
      <Navbar />
      <main className="min-h-screen pt-24">
        {/* Header */}
        <section className="py-20 px-4 sm:px-6 lg:px-8">
          <div className="max-w-4xl mx-auto text-center">
            <h1 className="text-4xl sm:text-5xl font-bold tracking-tight mb-6">
              Simple, transparent{" "}
              <span className="gradient-text">pricing</span>
            </h1>
            <p className="text-xl text-text-secondary max-w-2xl mx-auto mb-10">
              Choose the plan that fits your needs. No hidden fees, no surprises.
            </p>

            {/* Toggle */}
            <div className="inline-flex items-center rounded-lg border border-border bg-surface-elevated p-1">
              <button
                className={`px-6 py-2 rounded-md text-sm font-medium transition-colors ${
                  tab === "individual"
                    ? "bg-primary text-white"
                    : "text-text-secondary hover:text-foreground"
                }`}
                onClick={() => setTab("individual")}
              >
                Individual
              </button>
              <button
                className={`px-6 py-2 rounded-md text-sm font-medium transition-colors ${
                  tab === "enterprise"
                    ? "bg-primary text-white"
                    : "text-text-secondary hover:text-foreground"
                }`}
                onClick={() => setTab("enterprise")}
              >
                Enterprise
              </button>
            </div>
          </div>
        </section>

        {/* Plans */}
        <FadeIn>
          <section className="pb-20 px-4 sm:px-6 lg:px-8">
            <div className="max-w-7xl mx-auto">
              <div className="grid md:grid-cols-3 gap-8">
                {plans.map((plan) => (
                  <Card
                    key={plan.name}
                    glow={plan.popular}
                    className={`p-8 flex flex-col ${
                      plan.popular ? "border-primary/50 relative" : ""
                    }`}
                  >
                    {plan.popular && (
                      <div className="absolute -top-3 left-1/2 -translate-x-1/2">
                        <span className="px-4 py-1 text-xs font-medium rounded-full bg-primary text-white">
                          Most Popular
                        </span>
                      </div>
                    )}
                    <h3 className="text-xl font-bold mb-2">{plan.name}</h3>
                    <div className="mb-4">
                      <span className="text-4xl font-bold">{plan.price}</span>
                      <span className="text-text-muted">{plan.period}</span>
                    </div>
                    <p className="text-text-secondary text-sm mb-6">
                      {plan.description}
                    </p>
                    <ul className="space-y-3 mb-8 flex-1">
                      {plan.features.map((feature) => (
                        <li
                          key={feature}
                          className="flex items-start gap-2 text-sm text-text-secondary"
                        >
                          <CheckCircle2 className="w-4 h-4 text-secondary shrink-0 mt-0.5" />
                          {feature}
                        </li>
                      ))}
                    </ul>
                    <Link href={plan.name === "Enterprise" ? "/contact" : "/signup"}>
                      <Button variant={plan.variant} className="w-full">
                        {plan.cta}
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
          <section className="py-20 px-4 sm:px-6 lg:px-8 bg-surface-elevated">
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
      </main>
      <Footer />
    </>
  );
}
