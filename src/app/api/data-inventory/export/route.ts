import { NextResponse } from "next/server";
import { auth } from "@/auth";
import { getBreaches } from "@/lib/providers/hibp";
import { getUserConnections, getUserProfiles, getUserSummaries } from "@/lib/providers";

const INTERNAL_FIELDS = ["PK", "SK", "GSI1PK", "GSI1SK"];

function stripInternal(items: Record<string, unknown>[]): Record<string, unknown>[] {
  return items.map((item) => {
    const clean: Record<string, unknown> = {};
    for (const [key, value] of Object.entries(item)) {
      if (!INTERNAL_FIELDS.includes(key)) {
        clean[key] = value;
      }
    }
    return clean;
  });
}

export async function GET() {
  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  const userId = session.user.id;

  const [breaches, connections, profiles, summaries] = await Promise.all([
    getBreaches(userId),
    getUserConnections(userId),
    getUserProfiles(userId),
    getUserSummaries(userId),
  ]);

  const exportData = {
    exportedAt: new Date().toISOString(),
    user: { id: userId, email: session.user.email },
    breaches: stripInternal(breaches as unknown as Record<string, unknown>[]),
    connections,
    profiles: stripInternal(profiles as Record<string, unknown>[]),
    summaries: stripInternal(summaries as Record<string, unknown>[]),
  };

  const date = new Date().toISOString().split("T")[0];

  return new NextResponse(JSON.stringify(exportData, null, 2), {
    headers: {
      "Content-Type": "application/json",
      "Content-Disposition": `attachment; filename="sorqua-export-${date}.json"`,
    },
  });
}
