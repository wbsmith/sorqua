import { getDynamoDBClient, TABLE } from "@/lib/dynamodb";
import { PutCommand } from "@aws-sdk/lib-dynamodb";
import { storeConnection } from "./oauth";
import type { OAuthConfig, ProviderProfile, SyncSummary } from "./types";

export function getGoogleConfig(): OAuthConfig {
  return {
    provider: "google",
    clientId: process.env.GOOGLE_CLIENT_ID!,
    clientSecret: process.env.GOOGLE_CLIENT_SECRET!,
    authUrl: "https://accounts.google.com/o/oauth2/v2/auth",
    tokenUrl: "https://oauth2.googleapis.com/token",
    scopes: ["openid", "https://www.googleapis.com/auth/userinfo.email", "https://www.googleapis.com/auth/userinfo.profile"],
    profileUrl: "https://www.googleapis.com/oauth2/v2/userinfo",
  };
}

export async function fetchProfile(accessToken: string): Promise<ProviderProfile> {
  const res = await fetch("https://www.googleapis.com/oauth2/v2/userinfo", {
    headers: { Authorization: `Bearer ${accessToken}` },
  });

  if (!res.ok) throw new Error(`Google profile fetch failed: ${res.status}`);

  const data = await res.json();
  return {
    id: data.id,
    name: data.name,
    email: data.email,
    picture: data.picture,
    raw: data,
  };
}

export async function syncData(
  userId: string,
  accessToken: string,
  tokens: { access_token: string; refresh_token?: string; expires_in?: number }
): Promise<SyncSummary> {
  try {
    const profile = await fetchProfile(accessToken);

    await storeConnection(userId, "google", tokens, {
      name: profile.name,
      email: profile.email,
      picture: profile.picture,
      googleId: profile.id,
    });

    const db = getDynamoDBClient();
    await db.send(new PutCommand({
      TableName: TABLE,
      Item: {
        PK: `USER#${userId}`,
        SK: `SUMMARY#google`,
        GSI1PK: `PROVIDER#google`,
        GSI1SK: `USER#${userId}`,
        provider: "google",
        type: "summary",
        itemCount: 1,
        lastSyncAt: new Date().toISOString(),
        status: "success",
        updatedAt: new Date().toISOString(),
      },
    }));

    return {
      provider: "google",
      type: "profile",
      itemCount: 1,
      lastSyncAt: new Date().toISOString(),
      status: "success",
    };
  } catch (error) {
    return {
      provider: "google",
      type: "profile",
      itemCount: 0,
      lastSyncAt: new Date().toISOString(),
      status: "error",
      error: error instanceof Error ? error.message : "Unknown error",
    };
  }
}
