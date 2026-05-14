import { NextResponse } from "next/server";
import { auth } from "@/auth";
import { ingestIncoming } from "@/lib/email-ingest";

export async function POST() {
  const session = await auth();
  if (!session?.user || session.user.role !== "admin") {
    return NextResponse.json({ error: "Forbidden" }, { status: 403 });
  }

  try {
    const stats = await ingestIncoming();
    return NextResponse.json(stats);
  } catch (error) {
    console.error("Ingest error:", error);
    const detail = error instanceof Error ? error.message : String(error);
    return NextResponse.json(
      { error: "Failed to ingest inbox", detail },
      { status: 500 },
    );
  }
}
