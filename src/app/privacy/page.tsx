import type { Metadata } from "next";
import Navbar from "@/components/layout/Navbar";
import Footer from "@/components/layout/Footer";

export const metadata: Metadata = {
  title: "Privacy Policy",
  description: "How sorqua collects, uses, and protects your personal information.",
};

export default function PrivacyPolicyPage() {
  return (
    <>
      <Navbar />
      <main className="min-h-screen pt-24">
        <section className="py-16 px-4 sm:px-6 lg:px-8">
          <div className="max-w-3xl mx-auto prose-custom">
            <h1 className="text-4xl font-bold tracking-tight mb-2">Privacy Policy</h1>
            <p className="text-text-muted mb-12">Last updated: February 21, 2026</p>

            <p className="text-text-secondary mb-8 text-lg leading-relaxed">
              sorqua (&quot;we,&quot; &quot;us,&quot; or &quot;our&quot;) is built on the principle that your data belongs to you. This Privacy Policy explains what information we collect, why we collect it, and how we protect it.
            </p>

            <Section title="1. Information We Collect">
              <Subsection title="Information you provide">
                <ul className="list-disc pl-6 space-y-2 text-text-secondary">
                  <li><strong>Account information</strong> — email address and password when you create an account.</li>
                  <li><strong>Imported data</strong> — files you upload from providers like Google, Meta, Microsoft, Amazon, and TikTok. These are processed to extract profile and activity summaries, then the raw files are deleted from our servers.</li>
                  <li><strong>Inquiry messages</strong> — if you contact us through our contact form.</li>
                </ul>
              </Subsection>
              <Subsection title="Information collected automatically">
                <ul className="list-disc pl-6 space-y-2 text-text-secondary">
                  <li><strong>Session data</strong> — we use a session cookie to keep you signed in. Sessions expire after 15 minutes of inactivity or 1 hour, whichever comes first.</li>
                  <li><strong>Breach monitoring data</strong> — when you run a privacy scan, we check your email address against the Have I Been Pwned database to identify past data breaches.</li>
                </ul>
              </Subsection>
            </Section>

            <Section title="2. How We Use Your Information">
              <ul className="list-disc pl-6 space-y-2 text-text-secondary">
                <li>To provide and maintain your account and dashboard.</li>
                <li>To process and display your imported data inventory.</li>
                <li>To monitor for data breaches associated with your email.</li>
                <li>To respond to your inquiries and support requests.</li>
                <li>To send account-related notifications (e.g., password reset codes).</li>
              </ul>
              <p className="text-text-secondary mt-4">
                We do <strong>not</strong> sell your personal information. We do <strong>not</strong> use your data for advertising. We do <strong>not</strong> share your data with third parties except as described below.
              </p>
            </Section>

            <Section title="3. Data Storage and Security">
              <p className="text-text-secondary">
                Your data is stored using Amazon Web Services (AWS) infrastructure in the United States. We use industry-standard security measures including:
              </p>
              <ul className="list-disc pl-6 space-y-2 text-text-secondary mt-4">
                <li>Encrypted data at rest in DynamoDB and S3.</li>
                <li>HTTPS for all data in transit.</li>
                <li>Authentication via AWS Cognito with secure password hashing.</li>
                <li>Session tokens signed with a secret key and short expiration windows.</li>
              </ul>
            </Section>

            <Section title="4. Third-Party Services">
              <p className="text-text-secondary mb-4">We use the following third-party services:</p>
              <ul className="list-disc pl-6 space-y-2 text-text-secondary">
                <li><strong>Amazon Web Services</strong> — hosting, database, storage, email delivery, and authentication.</li>
                <li><strong>Have I Been Pwned</strong> — breach monitoring (only your email address is sent to their API).</li>
              </ul>
              <p className="text-text-secondary mt-4">
                We do not use analytics trackers, advertising pixels, or social media tracking scripts.
              </p>
            </Section>

            <Section title="5. Data Retention and Deletion">
              <p className="text-text-secondary">
                You can delete your imported data at any time from your dashboard — either per provider or all at once. Raw uploaded files are automatically deleted from our servers after processing. When you request data deletion, the records are permanently removed from our database.
              </p>
              <p className="text-text-secondary mt-4">
                To delete your account entirely, contact us at{" "}
                <a href="mailto:support@sorqua.com" className="text-primary hover:underline">support@sorqua.com</a>.
              </p>
            </Section>

            <Section title="6. Your Rights">
              <p className="text-text-secondary mb-4">You have the right to:</p>
              <ul className="list-disc pl-6 space-y-2 text-text-secondary">
                <li><strong>Access</strong> your data — export everything from your dashboard at any time.</li>
                <li><strong>Delete</strong> your data — remove individual provider data or all records.</li>
                <li><strong>Portability</strong> — export your data as JSON for use elsewhere.</li>
                <li><strong>Correction</strong> — re-import data to update your records.</li>
              </ul>
            </Section>

            <Section title="7. Children's Privacy">
              <p className="text-text-secondary">
                sorqua is not intended for use by anyone under the age of 16. We do not knowingly collect personal information from children.
              </p>
            </Section>

            <Section title="8. Changes to This Policy">
              <p className="text-text-secondary">
                We may update this Privacy Policy from time to time. We will notify you of any material changes by posting the updated policy on this page with a revised &quot;Last updated&quot; date.
              </p>
            </Section>

            <Section title="9. Contact Us">
              <p className="text-text-secondary">
                If you have questions about this Privacy Policy or our data practices, contact us at{" "}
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

function Subsection({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="mb-4">
      <h3 className="text-base font-medium text-text-secondary mb-2">{title}</h3>
      {children}
    </div>
  );
}
