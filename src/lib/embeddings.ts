import { BedrockRuntimeClient, InvokeModelCommand } from "@aws-sdk/client-bedrock-runtime";

const MODEL_ID = "amazon.titan-embed-text-v2:0";

function getBedrockClient() {
  return new BedrockRuntimeClient({
    region: process.env.SES_REGION || "us-east-1",
    credentials: {
      accessKeyId: process.env.SES_ACCESS_KEY_ID!,
      secretAccessKey: process.env.SES_SECRET_ACCESS_KEY!,
    },
  });
}

export async function generateEmbedding(text: string): Promise<number[]> {
  const client = getBedrockClient();

  const response = await client.send(new InvokeModelCommand({
    modelId: MODEL_ID,
    contentType: "application/json",
    accept: "application/json",
    body: JSON.stringify({
      inputText: text,
      dimensions: 256,
    }),
  }));

  const result = JSON.parse(new TextDecoder().decode(response.body));
  return result.embedding;
}

export function buildBreachText(breach: Record<string, unknown>): string {
  const dataClasses = Array.isArray(breach.dataClasses)
    ? breach.dataClasses.join(", ")
    : "unknown data";
  return `Your email was found in the ${breach.title} breach on ${breach.breachDate}. Exposed data: ${dataClasses}.`;
}

export function buildProfileText(provider: string, profile: Record<string, unknown>): string {
  const parts: string[] = [];
  if (profile.name) parts.push(`name (${profile.name})`);
  if (profile.email) parts.push(`email (${profile.email})`);
  if (profile.picture) parts.push("profile picture");
  if (profile.postalCode) parts.push(`postal code (${profile.postalCode})`);
  if (profile.bio) parts.push(`bio`);
  if (profile.followerCount) parts.push(`follower count (${profile.followerCount})`);

  const label = provider.charAt(0).toUpperCase() + provider.slice(1);
  return `${label} has your ${parts.join(", ")}.`;
}
