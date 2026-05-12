import { NextRequest, NextResponse } from "next/server";
import { auth } from "@/auth";
import { queryByText } from "@/lib/vector-store";

export async function POST(req: NextRequest) {
  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  const body = await req.json();
  const { query, limit } = body;

  if (!query || typeof query !== "string") {
    return NextResponse.json({ error: "Query is required" }, { status: 400 });
  }

  const results = await queryByText(session.user.id, query, limit || 10);

  return NextResponse.json({ results });
}
