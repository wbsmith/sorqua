import { NextResponse } from "next/server";
import { auth } from "@/auth";
import { syncBreaches } from "@/lib/providers/hibp";

export async function POST() {
  const session = await auth();
  if (!session?.user?.id || !session?.user?.email) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  try {
    const summary = await syncBreaches(session.user.id, session.user.email);
    return NextResponse.json({ summary });
  } catch (error) {
    const message = error instanceof Error ? error.message : "Unknown error";
    console.error("HIBP sync error:", message);
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
