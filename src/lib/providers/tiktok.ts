import { getDynamoDBClient, TABLE } from "@/lib/dynamodb";
import { PutCommand } from "@aws-sdk/lib-dynamodb";
import { storeConnection } from "./oauth";
import type { OAuthConfig, ProviderProfile, SyncSummary } from "./types";

export function getTikTokConfig(): OAuthConfig {
  return {
    provider: "tiktok",
    clientId: process.env.TIKTOK_CLIENT_KEY!,
    clientSecret: process.env.TIKTOK_CLIENT_SECRET!,
    authUrl: "https://www.tiktok.com/v2/auth/authorize/",
    tokenUrl: "https://open.tiktokapis.com/v2/oauth/token/",
    scopes: ["user.info.basic", "user.info.profile", "user.info.stats"],
    profileUrl: "https://open.tiktokapis.com/v2/user/info/",
  };
}

export function buildTikTokAuthUrl(state: string, redirectUri: string): string {
  const config = getTikTokConfig();
  const params = new URLSearchParams({
    client_key: config.clientId,
    redirect_uri: redirectUri,
    response_type: "code",
    scope: config.scopes.join(","),
    state,
  });
  return `${config.authUrl}?${params.toString()}`;
}

export async function exchangeTikTokCode(
  code: string,
  redirectUri: string
): Promise<{ access_token: string; refresh_token?: string; expires_in?: number }> {
  const config = getTikTokConfig();

  const body = new URLSearchParams({
    client_key: config.clientId,
    client_secret: config.clientSecret,
    code,
    grant_type: "authorization_code",
    redirect_uri: redirectUri,
  });

  const res = await fetch(config.tokenUrl, {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: body.toString(),
  });

  if (!res.ok) throw new Error(`TikTok token exchange failed: ${res.status}`);

  const data = await res.json();
  return {
    access_token: data.access_token,
    refresh_token: data.refresh_token,
    expires_in: data.expires_in,
  };
}

export async function fetchProfile(accessToken: string): Promise<ProviderProfile> {
  const res = await fetch(
    "https://open.tiktokapis.com/v2/user/info/?fields=open_id,union_id,avatar_url,display_name,bio_description,follower_count,likes_count",
    {
      headers: { Authorization: `Bearer ${accessToken}` },
    }
  );

  if (!res.ok) throw new Error(`TikTok profile fetch failed: ${res.status}`);

  const data = await res.json();
  const user = data.data?.user;
  return {
    id: user?.open_id,
    name: user?.display_name,
    raw: {
      ...user,
      followerCount: user?.follower_count,
      likesCount: user?.likes_count,
      bio: user?.bio_description,
    },
  };
}

export async function syncData(
  userId: string,
  accessToken: string,
  tokens: { access_token: string; refresh_token?: string; expires_in?: number }
): Promise<SyncSummary> {
  try {
    const profile = await fetchProfile(accessToken);

    await storeConnection(userId, "tiktok", tokens, {
      name: profile.name,
      tiktokId: profile.id,
      bio: profile.raw?.bio,
      followerCount: profile.raw?.followerCount,
      likesCount: profile.raw?.likesCount,
    });

    const db = getDynamoDBClient();
    await db.send(new PutCommand({
      TableName: TABLE,
      Item: {
        PK: `USER#${userId}`,
        SK: `SUMMARY#tiktok`,
        GSI1PK: `PROVIDER#tiktok`,
        GSI1SK: `USER#${userId}`,
        provider: "tiktok",
        type: "summary",
        itemCount: 1,
        lastSyncAt: new Date().toISOString(),
        status: "success",
        updatedAt: new Date().toISOString(),
      },
    }));

    return {
      provider: "tiktok",
      type: "profile",
      itemCount: 1,
      lastSyncAt: new Date().toISOString(),
      status: "success",
    };
  } catch (error) {
    return {
      provider: "tiktok",
      type: "profile",
      itemCount: 0,
      lastSyncAt: new Date().toISOString(),
      status: "error",
      error: error instanceof Error ? error.message : "Unknown error",
    };
  }
}
