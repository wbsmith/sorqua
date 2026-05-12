import type { Metadata } from "next";
import Navbar from "@/components/layout/Navbar";
import Footer from "@/components/layout/Footer";

export const metadata: Metadata = {
  title: "Terms of Service",
  description: "Terms and conditions for using sorqua.",
};

export default function TermsPage() {
  return (
    <>
      <Navbar />
      <main className="min-h-screen pt-24">
        <section className="py-16 px-4 sm:px-6 lg:px-8">
          <div className="max-w-3xl mx-auto prose-custom">
            <h1 className="text-4xl font-bold tracking-tight mb-2">Terms of Service</h1>
            <p className="text-text-muted mb-12">Last updated: February 21, 2026</p>

            <p className="text-text-secondary mb-8 text-lg leading-relaxed">
              These Terms of Service (&quot;Terms&quot;) govern your use of the sorqua platform and services operated by sorqua (&quot;we,&quot; &quot;us,&quot; or &quot;our&quot;). By creating an account or using our services, you agree to these Terms.
            </p>

            <Section title="1. Account Registration">
              <p className="text-text-secondary">
                To use sorqua, you must create an account with a valid email address and password. You are responsible for maintaining the security of your account credentials and for all activity that occurs under your account. You must be at least 16 years old to use our services.
              </p>
            </Section>

            <Section title="2. Your Data">
              <p className="text-text-secondary mb-4">
                You retain full ownership of any data you import into sorqua. We do not claim any rights to your personal information. You grant us a limited license to process, store, and display your data solely for the purpose of providing our services to you.
              </p>
              <p className="text-text-secondary">
                You can export or delete your data at any time through your dashboard. When you delete data, it is permanently removed from our systems.
              </p>
            </Section>

            <Section title="3. Acceptable Use">
              <p className="text-text-secondary mb-4">You agree not to:</p>
              <ul className="list-disc pl-6 space-y-2 text-text-secondary">
                <li>Use the service for any unlawful purpose or in violation of any applicable laws.</li>
                <li>Upload malicious files, malware, or content designed to compromise our systems.</li>
                <li>Attempt to access other users&apos; accounts or data.</li>
                <li>Use automated tools to scrape, crawl, or extract data from our platform.</li>
                <li>Interfere with or disrupt the service or its infrastructure.</li>
                <li>Upload data that you do not have the right to possess or process.</li>
              </ul>
            </Section>

            <Section title="4. Service Availability">
              <p className="text-text-secondary">
                We strive to keep sorqua available and reliable, but we do not guarantee uninterrupted access. We may perform maintenance, updates, or modifications that temporarily affect availability. We will make reasonable efforts to notify you of planned downtime.
              </p>
            </Section>

            <Section title="5. Third-Party Data Sources">
              <p className="text-text-secondary">
                sorqua allows you to import data exported from third-party services (such as Google, Meta, Microsoft, Amazon, and TikTok). We are not affiliated with these companies and are not responsible for the accuracy or completeness of the data they provide in their exports. Your use of those services is governed by their respective terms.
              </p>
            </Section>

            <Section title="6. Breach Monitoring">
              <p className="text-text-secondary">
                Our privacy scan feature checks your email address against the Have I Been Pwned database. This is provided for informational purposes only. We do not guarantee the completeness or accuracy of breach data and cannot be held liable for damages resulting from undisclosed breaches.
              </p>
            </Section>

            <Section title="7. Limitation of Liability">
              <p className="text-text-secondary">
                To the maximum extent permitted by law, sorqua shall not be liable for any indirect, incidental, special, consequential, or punitive damages arising from your use of the service. Our total liability for any claim related to the service shall not exceed the amount you have paid us in the 12 months preceding the claim, or $100, whichever is greater.
              </p>
            </Section>

            <Section title="8. Disclaimer of Warranties">
              <p className="text-text-secondary">
                The service is provided &quot;as is&quot; and &quot;as available&quot; without warranties of any kind, whether express or implied, including but not limited to warranties of merchantability, fitness for a particular purpose, or non-infringement.
              </p>
            </Section>

            <Section title="9. Account Termination">
              <p className="text-text-secondary">
                You may close your account at any time by contacting us. We may suspend or terminate your account if you violate these Terms or engage in activity that harms our platform or other users. Upon termination, your data will be deleted in accordance with our Privacy Policy.
              </p>
            </Section>

            <Section title="10. Changes to These Terms">
              <p className="text-text-secondary">
                We may update these Terms from time to time. If we make material changes, we will notify you by posting the updated Terms on this page with a revised date. Your continued use of the service after changes take effect constitutes acceptance of the updated Terms.
              </p>
            </Section>

            <Section title="11. Governing Law">
              <p className="text-text-secondary">
                These Terms shall be governed by and construed in accordance with the laws of the United States. Any disputes arising from these Terms or your use of the service shall be resolved in the courts of competent jurisdiction.
              </p>
            </Section>

            <Section title="12. Contact Us">
              <p className="text-text-secondary">
                If you have questions about these Terms, contact us at{" "}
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
