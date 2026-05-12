import { NextRequest, NextResponse } from "next/server";
import { auth } from "@/auth";
import { getStoredTokens, refreshAccessToken } from "@/lib/providers/oauth";
import { getProviderConfig, syncProviderData, OAUTH_PROVIDERS } from "@/lib/providers";

export async function POST(req: NextRequest, { params }: { params: Promise<{ provider: string }> }) {
  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  const { provider } = await params;

  if (!OAUTH_PROVIDERS.includes(provider as typeof OAUTH_PROVIDERS[number])) {
    return NextResponse.json({ error: "Invalid provider" }, { status: 400 });
  }

  const storedTokens = await getStoredTokens(session.user.id, provider);
  if (!storedTokens) {
    return NextResponse.json({ error: "Provider not connected" }, { status: 400 });
  }

  let accessToken = storedTokens.accessToken;

  // Refresh if expired
  if (storedTokens.tokenExpiresAt && storedTokens.tokenExpiresAt < Math.floor(Date.now() / 1000)) {
    if (!storedTokens.refreshToken) {
      return NextResponse.json({ error: "Token expired and no refresh token" }, { status: 400 });
    }
    const config = getProviderConfig(provider);
    const refreshed = await refreshAccessToken(config, storedTokens.refreshToken);
    accessToken = refreshed.access_token;
  }

  const summary = await syncProviderData(provider, session.user.id, accessToken, {
    access_token: accessToken,
    refresh_token: storedTokens.refreshToken,
  });

  return NextResponse.json({ summary });
}
