import type { Metadata } from "next";
import Navbar from "@/components/layout/Navbar";
import Footer from "@/components/layout/Footer";

export const metadata: Metadata = {
  title: "Cookie Policy",
  description: "How sorqua uses cookies and similar technologies.",
};

export default function CookiePolicyPage() {
  return (
    <>
      <Navbar />
      <main className="min-h-screen pt-24">
        <section className="py-16 px-4 sm:px-6 lg:px-8">
          <div className="max-w-3xl mx-auto prose-custom">
            <h1 className="text-4xl font-bold tracking-tight mb-2">Cookie Policy</h1>
            <p className="text-text-muted mb-12">Last updated: February 21, 2026</p>

            <p className="text-text-secondary mb-8 text-lg leading-relaxed">
              sorqua uses a minimal number of cookies — only what is strictly necessary to keep you securely signed in. We do not use advertising cookies, analytics trackers, or third-party tracking scripts.
            </p>

            <Section title="1. What Are Cookies?">
              <p className="text-text-secondary">
                Cookies are small text files stored on your device by your web browser. They are widely used to make websites work, maintain your session, and remember preferences.
              </p>
            </Section>

            <Section title="2. Cookies We Use">
              <p className="text-text-secondary mb-4">
                We use only essential cookies required for the service to function:
              </p>
              <div className="overflow-x-auto">
                <table className="w-full text-sm text-text-secondary border border-border rounded-lg overflow-hidden">
                  <thead>
                    <tr className="bg-surface-elevated">
                      <th className="text-left p-3 font-medium border-b border-border">Cookie</th>
                      <th className="text-left p-3 font-medium border-b border-border">Purpose</th>
                      <th className="text-left p-3 font-medium border-b border-border">Duration</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr className="border-b border-border">
                      <td className="p-3 font-mono text-xs">authjs.session-token</td>
                      <td className="p-3">Keeps you signed in to your account. Contains a signed JWT with your session information.</td>
                      <td className="p-3">1 hour (or 15 minutes of inactivity)</td>
                    </tr>
                    <tr className="border-b border-border">
                      <td className="p-3 font-mono text-xs">authjs.csrf-token</td>
                      <td className="p-3">Protects against cross-site request forgery attacks on login and other forms.</td>
                      <td className="p-3">Session (cleared when you close your browser)</td>
                    </tr>
                    <tr>
                      <td className="p-3 font-mono text-xs">authjs.callback-url</td>
                      <td className="p-3">Remembers where to redirect you after signing in.</td>
                      <td className="p-3">Session</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </Section>

            <Section title="3. Cookies We Do Not Use">
              <p className="text-text-secondary mb-4">We do not use:</p>
              <ul className="list-disc pl-6 space-y-2 text-text-secondary">
                <li><strong>Analytics cookies</strong> — no Google Analytics, Mixpanel, Hotjar, or similar.</li>
                <li><strong>Advertising cookies</strong> — no ad tracking, retargeting, or conversion pixels.</li>
                <li><strong>Social media cookies</strong> — no Facebook, Twitter, or LinkedIn tracking widgets.</li>
                <li><strong>Third-party cookies</strong> — no cookies set by external domains.</li>
              </ul>
            </Section>

            <Section title="4. Managing Cookies">
              <p className="text-text-secondary">
                You can configure your browser to block or delete cookies. However, if you block our session cookie, you will not be able to sign in to your account. Since we only use essential cookies, there is no cookie banner or consent dialog — these cookies are required for the service to function.
              </p>
            </Section>

            <Section title="5. Changes to This Policy">
              <p className="text-text-secondary">
                If we ever introduce non-essential cookies, we will update this policy and provide a cookie consent mechanism before setting them.
              </p>
            </Section>

            <Section title="6. Contact Us">
              <p className="text-text-secondary">
                If you have questions about our use of cookies, contact us at{" "}
                <a href="mailto:support@sorqua.com" className="text-primary hover:underline">support@sorqua.com</a>.
              </p>
            </Section>
          </div>
        </section>
      </main>
      <Footer />
    </>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="mb-10">
      <h2 className="text-xl font-semibold mb-4">{title}</h2>
      {children}
    </div>
  );
}
