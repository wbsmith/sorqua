import type { Metadata } from "next";
import Link from "next/link";
import { ArrowRight, Building2, Users } from "lucide-react";
import Navbar from "@/components/layout/Navbar";
import Footer from "@/components/layout/Footer";
import Card from "@/components/ui/Card";
import FadeIn from "@/components/marketing/FadeIn";

export const metadata: Metadata = {
  title: "About",
  description:
    "sorqua helps enterprises become tech-enabled and individuals take control of their data.",
};

export default function AboutPage() {
  return (
    <>
      <Navbar />
      <main className="min-h-screen pt-24">
        <section className="py-20 px-4 sm:px-6 lg:px-8">
          <div className="max-w-4xl mx-auto text-center">
            <h1 className="text-4xl sm:text-5xl font-bold tracking-tight mb-6">
              About <span className="gradient-text">sorqua</span>
            </h1>
            <p className="text-xl text-text-secondary max-w-2xl mx-auto">
              We help organizations become genuinely tech-enabled — and we help
              individuals take control of their digital lives. Two missions,
              one platform.
            </p>
          </div>
        </section>

        <FadeIn>
          <section className="py-12 px-4 sm:px-6 lg:px-8">
            <div className="max-w-5xl mx-auto grid md:grid-cols-2 gap-8">
              <Link href="/about/enterprise" className="block group">
                <Card glow className="p-8 h-full">
                  <Building2 className="w-10 h-10 text-primary mb-4" />
                  <h2 className="text-2xl font-bold mb-3">For Enterprises</h2>
                  <p className="text-text-secondary mb-6">
                    We help PE firms, VCs, and their portfolio companies become
                    tech-enabled — starting with data, extending through AI, and
                    building the internal capability to sustain it.
                  </p>
                  <span className="text-primary font-medium inline-flex items-center gap-1 group-hover:gap-2 transition-all">
                    Learn more <ArrowRight className="w-4 h-4" />
                  </span>
                </Card>
              </Link>

              <Link href="/about/consumer" className="block group">
                <Card glow className="p-8 h-full">
                  <Users className="w-10 h-10 text-secondary mb-4" />
                  <h2 className="text-2xl font-bold mb-3">For Individuals</h2>
                  <p className="text-text-secondary mb-6">
                    Your data is being collected, traded, and exploited without
                    meaningful consent. We exist to give you visibility, control,
                    and real value from your digital identity.
                  </p>
                  <span className="text-secondary font-medium inline-flex items-center gap-1 group-hover:gap-2 transition-all">
                    Learn more <ArrowRight className="w-4 h-4" />
                  </span>
                </Card>
              </Link>
            </div>
          </section>
        </FadeIn>
      </main>
      <Footer />
    </>
  );
}
