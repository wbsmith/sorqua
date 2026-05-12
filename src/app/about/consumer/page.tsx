import type { Metadata } from "next";
import { Shield, Eye, Users, Heart } from "lucide-react";
import Navbar from "@/components/layout/Navbar";
import Footer from "@/components/layout/Footer";
import Card from "@/components/ui/Card";
import FadeIn from "@/components/marketing/FadeIn";

export const metadata: Metadata = {
  title: "About",
  description:
    "Learn about sorqua's mission to give individuals and enterprises control over their data.",
};

const values = [
  {
    icon: Shield,
    title: "Privacy-First",
    description:
      "Every product decision starts with privacy. We believe your data belongs to you, and we build technology that enforces that principle.",
  },
  {
    icon: Eye,
    title: "Transparency",
    description:
      "No black boxes. We give you full visibility into how your data is stored, shared, and used — always with your explicit consent.",
  },
  {
    icon: Users,
    title: "User Sovereignty",
    description:
      "You own your data. You decide who gets access, for how long, and under what terms. We never sell or share your data without permission.",
  },
  {
    icon: Heart,
    title: "Trust by Design",
    description:
      "We earn trust through action, not just words. Open audits, clear policies, and cryptographic proof of compliance.",
  },
];


export default function AboutPage() {
  return (
    <>
      <Navbar />
      <main className="min-h-screen pt-24">
        {/* Mission */}
        <section className="py-20 px-4 sm:px-6 lg:px-8">
          <div className="max-w-4xl mx-auto text-center">
            <h1 className="text-4xl sm:text-5xl font-bold tracking-tight mb-6">
              Our <span className="gradient-text">Mission</span>
            </h1>
            <p className="text-xl text-text-secondary max-w-2xl mx-auto">
              We believe the relationship between people and their data is
              fundamentally broken. sorqua exists to fix it — empowering
              every individual to own, protect, and benefit from their personal
              information.
            </p>
          </div>
        </section>

        {/* Story */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8 bg-surface-elevated">
            <div className="max-w-4xl mx-auto">
              <h2 className="text-3xl font-bold mb-8 text-center">Our Story</h2>
              <div className="space-y-6 text-text-secondary text-lg leading-relaxed">
                <p>
                  sorqua was founded in 2024 by a team of engineers, privacy
                  advocates, and security researchers who saw firsthand how
                  personal data was being collected, traded, and exploited
                  without meaningful consent.
                </p>
                <p>
                  We built sorqua to create a world where data flows
                  transparently, where individuals have real control over their
                  digital identities, and where businesses can thrive by
                  respecting — not exploiting — their users.
                </p>
                <p>
                  Today, sorqua serves thousands of individuals and
                  organizations across industries, from healthcare to finance
                  to government, helping them navigate the complex landscape of
                  data privacy and governance.
                </p>
              </div>
            </div>
          </section>
        </FadeIn>

        {/* Values */}
        <FadeIn>
          <section className="py-20 px-4 sm:px-6 lg:px-8">
            <div className="max-w-7xl mx-auto">
              <h2 className="text-3xl font-bold mb-12 text-center">
                Our Values
              </h2>
              <div className="grid md:grid-cols-2 gap-8">
                {values.map((value) => (
                  <Card key={value.title} glow className="p-8">
                    <value.icon className="w-10 h-10 text-primary mb-4" />
                    <h3 className="text-xl font-semibold mb-2">{value.title}</h3>
                    <p className="text-text-secondary">{value.description}</p>
                  </Card>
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
