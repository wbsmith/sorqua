import { NextRequest, NextResponse } from "next/server";
import { auth } from "@/auth";
import { generateState, storeOAuthState, buildAuthUrl, getRedirectUri } from "@/lib/providers/oauth";
import { buildTikTokAuthUrl } from "@/lib/providers/tiktok";
import { getProviderConfig, OAUTH_PROVIDERS, disconnectProvider } from "@/lib/providers";

export async function POST(req: NextRequest, { params }: { params: Promise<{ provider: string }> }) {
  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  const { provider } = await params;

  if (!OAUTH_PROVIDERS.includes(provider as typeof OAUTH_PROVIDERS[number])) {
    return NextResponse.json({ error: "Invalid provider" }, { status: 400 });
  }

  const state = generateState();
  await storeOAuthState(state, provider, session.user.id);

  const redirectUri = getRedirectUri(req, provider);

  let authUrl: string;
  if (provider === "tiktok") {
    authUrl = buildTikTokAuthUrl(state, redirectUri);
  } else {
    const config = getProviderConfig(provider);
    authUrl = buildAuthUrl(config, state, redirectUri);
  }

  return NextResponse.json({ authUrl });
}

export async function DELETE(req: NextRequest, { params }: { params: Promise<{ provider: string }> }) {
  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  const { provider } = await params;

  await disconnectProvider(session.user.id, provider);

  return NextResponse.json({ success: true });
}
