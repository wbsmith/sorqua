import { NextRequest, NextResponse } from "next/server";
import {
  CognitoIdentityProviderClient,
  ForgotPasswordCommand,
} from "@aws-sdk/client-cognito-identity-provider";
import crypto from "crypto";

function computeSecretHash(username: string): string {
  const hmac = crypto.createHmac("SHA256", process.env.AUTH_COGNITO_SECRET!);
  hmac.update(username + process.env.AUTH_COGNITO_ID!);
  return hmac.digest("base64");
}

export async function POST(req: NextRequest) {
  const { email } = await req.json();

  if (!email) {
    return NextResponse.json({ error: "Email is required" }, { status: 400 });
  }

  const client = new CognitoIdentityProviderClient({
    region: process.env.SES_REGION || "us-east-1",
  });

  try {
    await client.send(
      new ForgotPasswordCommand({
        ClientId: process.env.AUTH_COGNITO_ID!,
        Username: email,
        SecretHash: computeSecretHash(email),
      })
    );
  } catch {
    // Don't leak whether the email exists — always return success
  }

  return NextResponse.json({ success: true });
}
