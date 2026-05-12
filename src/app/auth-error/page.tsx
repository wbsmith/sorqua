"use client";

import { useSearchParams } from "next/navigation";
import { Suspense } from "react";
import Link from "next/link";
import Image from "next/image";
import { AlertTriangle } from "lucide-react";
import Button from "@/components/ui/Button";

function AuthErrorContent() {
  const searchParams = useSearchParams();
  const error = searchParams.get("error");

  return (
    <div className="min-h-screen flex items-center justify-center px-4">
      <div className="w-full max-w-md text-center">
        <Link href="/" className="inline-flex items-center gap-2 mb-6">
          <Image src="/sorqua-logo.svg" alt="sorqua" width={32} height={32} className="rounded-full" />
          <span className="text-2xl font-semibold">
            user<span className="text-primary">data</span>
          </span>
        </Link>

        <div className="flex justify-center mb-4">
          <AlertTriangle className="w-12 h-12 text-yellow-500" />
        </div>

        <h1 className="text-2xl font-bold mb-2">Authentication Error</h1>
        <p className="text-text-secondary mb-4">
          Something went wrong during sign in.
        </p>

        {error && (
          <div className="bg-surface-elevated border border-border rounded-lg p-4 mb-6 text-left">
            <p className="text-sm font-mono text-text-muted">
              Error: <span className="text-foreground">{error}</span>
            </p>
          </div>
        )}

        <div className="flex gap-3 justify-center">
          <Link href="/login">
            <Button>Try Again</Button>
          </Link>
          <Link href="/">
            <Button variant="outline">Go Home</Button>
          </Link>
        </div>
      </div>
    </div>
  );
}

export default function AuthErrorPage() {
  return (
    <Suspense>
      <AuthErrorContent />
    </Suspense>
  );
}
