import { NextRequest, NextResponse } from "next/server";
import {
  CognitoIdentityProviderClient,
  ConfirmForgotPasswordCommand,
} from "@aws-sdk/client-cognito-identity-provider";
import crypto from "crypto";

function computeSecretHash(username: string): string {
  const hmac = crypto.createHmac("SHA256", process.env.AUTH_COGNITO_SECRET!);
  hmac.update(username + process.env.AUTH_COGNITO_ID!);
  return hmac.digest("base64");
}

export async function POST(req: NextRequest) {
  const { email, code, newPassword } = await req.json();

  if (!email || !code || !newPassword) {
    return NextResponse.json(
      { error: "Email, code, and new password are required" },
      { status: 400 }
    );
  }

  const client = new CognitoIdentityProviderClient({
    region: process.env.SES_REGION || "us-east-1",
  });

  try {
    await client.send(
      new ConfirmForgotPasswordCommand({
        ClientId: process.env.AUTH_COGNITO_ID!,
        Username: email,
        ConfirmationCode: code,
        Password: newPassword,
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
    if (err.name === "InvalidPasswordException") {
      return NextResponse.json({ error: err.message || "Password does not meet requirements" }, { status: 400 });
    }
    return NextResponse.json({ error: "Password reset failed" }, { status: 500 });
  }
}
