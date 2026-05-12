"use client";

import { useState, FormEvent } from "react";
import { CheckCircle2, AlertCircle, Loader2 } from "lucide-react";
import Card from "@/components/ui/Card";
import Button from "@/components/ui/Button";
import Input from "@/components/ui/Input";

export default function RequestAccessForm({ paper }: { paper: string }) {
  const [submitted, setSubmitted] = useState(false);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setError("");
    setLoading(true);

    const form = e.currentTarget;
    const fd = new FormData(form);

    try {
      const res = await fetch("/api/research-request", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: fd.get("name"),
          email: fd.get("email"),
          organization: fd.get("organization"),
          role: fd.get("role"),
          paper,
        }),
      });

      if (!res.ok) throw new Error("Request failed");
      setSubmitted(true);
    } catch {
      setError(
        "Something went wrong. Please try again or email hello@sorqua.com."
      );
    } finally {
      setLoading(false);
    }
  };

  if (submitted) {
    return (
      <Card className="p-8 text-center my-10">
        <CheckCircle2 className="w-12 h-12 text-secondary mx-auto mb-4" />
        <h3 className="text-xl font-bold mb-2">Request received</h3>
        <p className="text-text-secondary">
          We&apos;ll review your request and follow up shortly.
        </p>
      </Card>
    );
  }

  return (
    <Card glow className="p-8 my-10">
      <h3 className="text-xl font-bold mb-2">Request Access to This Paper</h3>
      <p className="text-text-secondary mb-6 text-sm">
        Submit your details and we&apos;ll follow up with access to the full
        paper.
      </p>
      <form onSubmit={handleSubmit} className="space-y-4">
        <div className="grid sm:grid-cols-2 gap-4">
          <Input name="name" label="Name" placeholder="Your name" required />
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
            name="role"
            required
            className="w-full px-4 py-3 rounded-lg bg-surface-elevated border border-border text-foreground focus:outline-none focus:border-primary focus:ring-1 focus:ring-primary transition-colors"
          >
            <option value="">Select your role</option>
            <option value="Investor">Investor</option>
            <option value="Enterprise Leader">Enterprise Leader</option>
            <option value="Researcher">Researcher</option>
            <option value="Engineer">Engineer</option>
            <option value="Other">Other</option>
          </select>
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
              Submitting...
            </>
          ) : (
            "Request Access"
          )}
        </Button>
      </form>
    </Card>
  );
}
