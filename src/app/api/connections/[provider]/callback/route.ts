import { NextRequest, NextResponse } from "next/server";
import { verifyOAuthState, exchangeCode, getRedirectUri } from "@/lib/providers/oauth";
import { exchangeTikTokCode } from "@/lib/providers/tiktok";
import { getProviderConfig, syncProviderData } from "@/lib/providers";

export async function GET(req: NextRequest, { params }: { params: Promise<{ provider: string }> }) {
  const { provider } = await params;
  const { searchParams } = new URL(req.url);
  const code = searchParams.get("code");
  const state = searchParams.get("state");
  const error = searchParams.get("error");

  // Build redirect URL using forwarded headers (Amplify SSR pattern)
  const host = req.headers.get("x-forwarded-host") || req.headers.get("host") || "localhost:3000";
  const proto = req.headers.get("x-forwarded-proto") || "https";
  const baseUrl = `${proto}://${host}`;

  if (error) {
    return NextResponse.redirect(`${baseUrl}/dashboard/connections?error=${encodeURIComponent(error)}`);
  }

  if (!code || !state) {
    return NextResponse.redirect(`${baseUrl}/dashboard/connections?error=missing_params`);
  }

  const stateData = await verifyOAuthState(state);
  if (!stateData) {
    return NextResponse.redirect(`${baseUrl}/dashboard/connections?error=invalid_state`);
  }

  if (stateData.provider !== provider) {
    return NextResponse.redirect(`${baseUrl}/dashboard/connections?error=provider_mismatch`);
  }

  try {
    const redirectUri = getRedirectUri(req, provider);
    let tokens: { access_token: string; refresh_token?: string; expires_in?: number };

    if (provider === "tiktok") {
      tokens = await exchangeTikTokCode(code, redirectUri);
    } else {
      const config = getProviderConfig(provider);
      tokens = await exchangeCode(config, code, redirectUri);
    }

    await syncProviderData(provider, stateData.userId, tokens.access_token, tokens);

    return NextResponse.redirect(`${baseUrl}/dashboard/connections?connected=${provider}`);
  } catch (err) {
    const message = err instanceof Error ? err.message : "Unknown error";
    return NextResponse.redirect(`${baseUrl}/dashboard/connections?error=${encodeURIComponent(message)}`);
  }
}
