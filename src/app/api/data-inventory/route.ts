import { NextResponse } from "next/server";
import { auth } from "@/auth";
import { getBreaches } from "@/lib/providers/hibp";
import { getUserConnections, getUserProfiles, getUserSummaries } from "@/lib/providers";

const EMPTY_RESPONSE = {
  breaches: [],
  connections: [],
  profiles: [],
  summaries: [],
  stats: { breachCount: 0, connectionCount: 0, profileCount: 0 },
};

export async function GET() {
  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  if (!process.env.DYNAMODB_TABLE) {
    return NextResponse.json(EMPTY_RESPONSE);
  }

  try {
    const userId = session.user.id;

    const [breaches, connections, profiles, summaries] = await Promise.all([
      getBreaches(userId),
      getUserConnections(userId),
      getUserProfiles(userId),
      getUserSummaries(userId),
    ]);

    return NextResponse.json({
      breaches,
      connections,
      profiles,
      summaries,
      stats: {
        breachCount: breaches.length,
        connectionCount: connections.filter((c) => c.status === "connected").length,
        profileCount: profiles.length,
      },
    });
  } catch (error) {
    console.error("Data inventory error:", error instanceof Error ? error.message : error);
    return NextResponse.json(EMPTY_RESPONSE);
  }
}
