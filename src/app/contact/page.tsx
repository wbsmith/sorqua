"use client";

import { useState, FormEvent } from "react";
import { useSearchParams } from "next/navigation";
import { Suspense } from "react";
import { Mail, MapPin, Phone, CheckCircle2, AlertCircle, Loader2 } from "lucide-react";
import Navbar from "@/components/layout/Navbar";
import Footer from "@/components/layout/Footer";
import Card from "@/components/ui/Card";
import Button from "@/components/ui/Button";
import Input from "@/components/ui/Input";

const audienceMap: Record<string, string> = {
  "venture-capital": "VC / Growth Investor",
  "private-equity": "PE / Portfolio Manager",
  enterprise: "Enterprise",
  "small-business": "Small Business",
  personal: "Individual",
};

function ContactForm() {
  const searchParams = useSearchParams();
  const audienceParam = searchParams.get("audience") || "";
  const defaultAudience = audienceMap[audienceParam] || "";

  const [submitted, setSubmitted] = useState(false);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setError("");
    setLoading(true);

    const form = e.currentTarget;
    const formData = new FormData(form);

    try {
      const res = await fetch("/api/contact", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: formData.get("name"),
          email: formData.get("email"),
          organization: formData.get("organization"),
          audienceType: formData.get("audienceType"),
          message: formData.get("message"),
        }),
      });

      if (!res.ok) {
        throw new Error("Failed to send message");
      }

      setSubmitted(true);
    } catch {
      setError("Something went wrong. Please try again or email us directly at hello@sorqua.com.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <>
      <Navbar />
      <main className="min-h-screen pt-24">
        <section className="py-20 px-4 sm:px-6 lg:px-8">
          <div className="max-w-7xl mx-auto">
            <div className="text-center mb-16">
              <h1 className="text-4xl sm:text-5xl font-bold tracking-tight mb-6">
                Get in <span className="gradient-text">touch</span>
              </h1>
              <p className="text-xl text-text-secondary max-w-2xl mx-auto">
                Have a question or want to learn more? We&apos;d love to hear
                from you.
              </p>
            </div>

            <div className="grid lg:grid-cols-3 gap-12">
              {/* Form */}
              <div className="lg:col-span-2">
                {submitted ? (
                  <Card className="p-12 text-center">
                    <CheckCircle2 className="w-16 h-16 text-secondary mx-auto mb-6" />
                    <h2 className="text-2xl font-bold mb-2">Message sent!</h2>
                    <p className="text-text-secondary">
                      Thank you for reaching out. We&apos;ll get back to you
                      within 24 hours.
                    </p>
                  </Card>
                ) : (
                  <Card className="p-8">
                    <form onSubmit={handleSubmit} className="space-y-6">
                      <div className="grid sm:grid-cols-2 gap-6">
                        <Input
                          name="name"
                          label="Name"
                          placeholder="Your name"
                          required
                        />
                        <Input
                          name="email"
                          label="Email"
                          type="email"
                          placeholder="you@example.com"
                          required
                        />
                      </div>
                      <Input
                        name="organization"
                        label="Organization"
                        placeholder="Company or organization (optional)"
                      />
                      <div className="w-full">
                        <label className="block text-sm font-medium text-text-secondary mb-2">
                          I am a...
                        </label>
                        <select
                          name="audienceType"
                          defaultValue={defaultAudience}
                          className="w-full px-4 py-3 rounded-lg bg-surface-elevated border border-border text-foreground focus:outline-none focus:border-primary focus:ring-1 focus:ring-primary transition-colors"
                        >
                          <option value="">Select audience type</option>
                          <option value="VC / Growth Investor">VC / Growth Investor</option>
                          <option value="PE / Portfolio Manager">PE / Portfolio Manager</option>
                          <option value="Enterprise">Enterprise</option>
                          <option value="Small Business">Small Business</option>
                          <option value="Individual">Individual</option>
                          <option value="Other">Other</option>
                        </select>
                      </div>
                      <div className="w-full">
                        <label className="block text-sm font-medium text-text-secondary mb-2">
                          Message
                        </label>
                        <textarea
                          name="message"
                          rows={5}
                          placeholder="Tell us how we can help..."
                          required
                          className="w-full px-4 py-3 rounded-lg bg-surface-elevated border border-border text-foreground placeholder:text-text-muted focus:outline-none focus:border-primary focus:ring-1 focus:ring-primary transition-colors resize-none"
                        />
                      </div>

                      {error && (
                        <div className="flex items-center gap-2 text-red-400 text-sm">
                          <AlertCircle className="w-4 h-4 shrink-0" />
                          {error}
                        </div>
                      )}

                      <Button type="submit" size="lg" className="w-full" disabled={loading}>
                        {loading ? (
                          <>
                            <Loader2 className="w-5 h-5 mr-2 animate-spin" />
                            Sending...
                          </>
                        ) : (
                          "Send Message"
                        )}
                      </Button>
                    </form>
                  </Card>
                )}
              </div>

              {/* Sidebar */}
              <div className="space-y-6">
                <Card className="p-6">
                  <Mail className="w-8 h-8 text-primary mb-3" />
                  <h3 className="font-semibold mb-1">Email</h3>
                  <p className="text-text-secondary text-sm">
                    hello@sorqua.com
                  </p>
                </Card>
                <Card className="p-6">
                  <Phone className="w-8 h-8 text-primary mb-3" />
                  <h3 className="font-semibold mb-1">Phone</h3>
                  <p className="text-text-secondary text-sm">
                    415.894.9672
                  </p>
                </Card>
                <Card className="p-6">
                  <MapPin className="w-8 h-8 text-primary mb-3" />
                  <h3 className="font-semibold mb-1">Office</h3>
                  <p className="text-text-secondary text-sm">
                    San Francisco, CA
                    <br />
                    United States
                  </p>
                </Card>
              </div>
            </div>
          </div>
        </section>
      </main>
      <Footer />
    </>
  );
}

export default function ContactPage() {
  return (
    <Suspense>
      <ContactForm />
    </Suspense>
  );
}
