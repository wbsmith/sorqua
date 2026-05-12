import crypto from "crypto";
import { getDynamoDBClient, TABLE } from "@/lib/dynamodb";
import { PutCommand, GetCommand, DeleteCommand } from "@aws-sdk/lib-dynamodb";
import type { OAuthConfig } from "./types";

const ENCRYPTION_ALGORITHM = "aes-256-gcm";

function getEncryptionKey(): Buffer {
  const key = process.env.TOKEN_ENCRYPTION_KEY;
  if (!key) throw new Error("TOKEN_ENCRYPTION_KEY not configured");
  return Buffer.from(key, "hex");
}

export function encryptToken(token: string): string {
  const key = getEncryptionKey();
  const iv = crypto.randomBytes(16);
  const cipher = crypto.createCipheriv(ENCRYPTION_ALGORITHM, key, iv);
  let encrypted = cipher.update(token, "utf8", "hex");
  encrypted += cipher.final("hex");
  const authTag = cipher.getAuthTag().toString("hex");
  return `${iv.toString("hex")}:${authTag}:${encrypted}`;
}

export function decryptToken(encrypted: string): string {
  const key = getEncryptionKey();
  const [ivHex, authTagHex, data] = encrypted.split(":");
  const iv = Buffer.from(ivHex, "hex");
  const authTag = Buffer.from(authTagHex, "hex");
  const decipher = crypto.createDecipheriv(ENCRYPTION_ALGORITHM, key, iv);
  decipher.setAuthTag(authTag);
  let decrypted = decipher.update(data, "hex", "utf8");
  decrypted += decipher.final("utf8");
  return decrypted;
}

export function generateState(): string {
  return crypto.randomBytes(32).toString("hex");
}

export async function storeOAuthState(state: string, provider: string, userId: string): Promise<void> {
  const db = getDynamoDBClient();
  const ttl = Math.floor(Date.now() / 1000) + 600; // 10 minutes

  await db.send(new PutCommand({
    TableName: TABLE,
    Item: {
      PK: `OAUTH_STATE#${state}`,
      SK: `STATE`,
      provider,
      userId,
      ttl,
      createdAt: new Date().toISOString(),
    },
  }));
}

export async function verifyOAuthState(state: string): Promise<{ provider: string; userId: string } | null> {
  const db = getDynamoDBClient();

  const result = await db.send(new GetCommand({
    TableName: TABLE,
    Key: { PK: `OAUTH_STATE#${state}`, SK: `STATE` },
  }));

  if (!result.Item) return null;

  // Delete used state
  await db.send(new DeleteCommand({
    TableName: TABLE,
    Key: { PK: `OAUTH_STATE#${state}`, SK: `STATE` },
  }));

  // Check TTL
  if (result.Item.ttl < Math.floor(Date.now() / 1000)) return null;

  return { provider: result.Item.provider, userId: result.Item.userId };
}

export function buildAuthUrl(config: OAuthConfig, state: string, redirectUri: string): string {
  const params = new URLSearchParams({
    client_id: config.clientId,
    redirect_uri: redirectUri,
    response_type: "code",
    scope: config.scopes.join(" "),
    state,
  });

  return `${config.authUrl}?${params.toString()}`;
}

export async function exchangeCode(
  config: OAuthConfig,
  code: string,
  redirectUri: string
): Promise<{ access_token: string; refresh_token?: string; expires_in?: number }> {
  const body = new URLSearchParams({
    client_id: config.clientId,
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

  if (!res.ok) {
    const text = await res.text();
    throw new Error(`Token exchange failed: ${res.status} ${text}`);
  }

  return res.json();
}

export async function refreshAccessToken(
  config: OAuthConfig,
  refreshToken: string
): Promise<{ access_token: string; refresh_token?: string; expires_in?: number }> {
  const body = new URLSearchParams({
    client_id: config.clientId,
    client_secret: config.clientSecret,
    refresh_token: refreshToken,
    grant_type: "refresh_token",
  });

  const res = await fetch(config.tokenUrl, {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: body.toString(),
  });

  if (!res.ok) {
    throw new Error(`Token refresh failed: ${res.status}`);
  }

  return res.json();
}

export async function storeConnection(
  userId: string,
  provider: string,
  tokens: { access_token: string; refresh_token?: string; expires_in?: number },
  profile: Record<string, unknown>
): Promise<void> {
  const db = getDynamoDBClient();

  await db.send(new PutCommand({
    TableName: TABLE,
    Item: {
      PK: `USER#${userId}`,
      SK: `CONNECTION#${provider}`,
      GSI1PK: `PROVIDER#${provider}`,
      GSI1SK: `USER#${userId}`,
      provider,
      type: "connection",
      status: "connected",
      accessToken: encryptToken(tokens.access_token),
      refreshToken: tokens.refresh_token ? encryptToken(tokens.refresh_token) : undefined,
      tokenExpiresAt: tokens.expires_in
        ? Math.floor(Date.now() / 1000) + tokens.expires_in
        : undefined,
      connectedAt: new Date().toISOString(),
      lastSyncAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
    },
  }));

  await db.send(new PutCommand({
    TableName: TABLE,
    Item: {
      PK: `USER#${userId}`,
      SK: `PROFILE#${provider}`,
      GSI1PK: `PROVIDER#${provider}`,
      GSI1SK: `USER#${userId}`,
      provider,
      type: "profile",
      ...profile,
      updatedAt: new Date().toISOString(),
    },
  }));
}

export async function getStoredTokens(
  userId: string,
  provider: string
): Promise<{ accessToken: string; refreshToken?: string; tokenExpiresAt?: number } | null> {
  const db = getDynamoDBClient();

  const result = await db.send(new GetCommand({
    TableName: TABLE,
    Key: { PK: `USER#${userId}`, SK: `CONNECTION#${provider}` },
  }));

  if (!result.Item || result.Item.status !== "connected") return null;

  return {
    accessToken: decryptToken(result.Item.accessToken),
    refreshToken: result.Item.refreshToken ? decryptToken(result.Item.refreshToken) : undefined,
    tokenExpiresAt: result.Item.tokenExpiresAt,
  };
}

export function getRedirectUri(req: Request, provider: string): string {
  const url = new URL(req.url);
  const host = req.headers.get("x-forwarded-host") || req.headers.get("host") || url.host;
  const proto = req.headers.get("x-forwarded-proto") || "https";
  return `${proto}://${host}/api/connections/${provider}/callback`;
}
