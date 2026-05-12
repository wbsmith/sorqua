import { NextRequest, NextResponse } from "next/server";
import {
  CognitoIdentityProviderClient,
  ConfirmSignUpCommand,
} from "@aws-sdk/client-cognito-identity-provider";
import crypto from "crypto";

function computeSecretHash(username: string): string {
  const hmac = crypto.createHmac("SHA256", process.env.AUTH_COGNITO_SECRET!);
  hmac.update(username + process.env.AUTH_COGNITO_ID!);
  return hmac.digest("base64");
}

export async function POST(req: NextRequest) {
  const { email, code } = await req.json();

  if (!email || !code) {
    return NextResponse.json({ error: "Email and verification code are required" }, { status: 400 });
  }

  const client = new CognitoIdentityProviderClient({
    region: process.env.SES_REGION || "us-east-1",
  });

  try {
    await client.send(
      new ConfirmSignUpCommand({
        ClientId: process.env.AUTH_COGNITO_ID!,
        Username: email,
        ConfirmationCode: code,
        SecretHash: computeSecretHash(email),
      })
    );

    return NextResponse.json({ success: true });
  } catch (error: unknown) {
    const err = error as { name?: string; message?: string };
    if (err.name === "CodeMismatchException") {
      return NextResponse.json({ error: "Invalid verification code" }, { status: 400 });
    }
    if (err.name === "ExpiredCodeException") {
      return NextResponse.json({ error: "Verification code has expired. Please request a new one." }, { status: 400 });
    }
    return NextResponse.json({ error: err.message || "Verification failed" }, { status: 500 });
  }
}
