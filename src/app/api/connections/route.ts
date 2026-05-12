import { NextResponse } from "next/server";
import { auth } from "@/auth";
import { getUserConnections } from "@/lib/providers";

export async function GET() {
  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  try {
    const connections = await getUserConnections(session.user.id);
    return NextResponse.json({ connections });
  } catch (error) {
    console.error("Connections error:", error instanceof Error ? error.message : error);
    return NextResponse.json({ connections: [] });
  }
}
