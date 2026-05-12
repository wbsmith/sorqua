export interface ProviderConnection {
  provider: string;
  status: "connected" | "disconnected" | "error" | "pending";
  connectedAt?: string;
  lastSyncAt?: string;
  accessToken?: string;
  refreshToken?: string;
  tokenExpiresAt?: number;
  profile?: ProviderProfile;
  error?: string;
}

export interface ProviderProfile {
  id?: string;
  name?: string;
  email?: string;
  picture?: string;
  raw?: Record<string, unknown>;
}

export interface BreachRecord {
  name: string;
  title: string;
  domain: string;
  breachDate: string;
  addedDate: string;
  modifiedDate: string;
  pwnCount: number;
  description: string;
  dataClasses: string[];
  isVerified: boolean;
  isSensitive: boolean;
  isRetired: boolean;
  isSpamList: boolean;
  isMalware: boolean;
  logoPath?: string;
}

export interface DataInventoryItem {
  type: "breach" | "connection" | "profile" | "summary";
  provider: string;
  data: Record<string, unknown>;
  updatedAt: string;
}

export interface SyncSummary {
  provider: string;
  type: string;
  itemCount: number;
  lastSyncAt: string;
  status: "success" | "error";
  error?: string;
}

export interface OAuthConfig {
  clientId: string;
  clientSecret: string;
  authUrl: string;
  tokenUrl: string;
  scopes: string[];
  profileUrl: string;
  provider: string;
}

export type ProviderName = "google" | "meta" | "microsoft" | "amazon" | "tiktok" | "hibp";
