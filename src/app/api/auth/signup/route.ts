import { NextRequest, NextResponse } from "next/server";
import {
  CognitoIdentityProviderClient,
  SignUpCommand,
} from "@aws-sdk/client-cognito-identity-provider";
import crypto from "crypto";

function computeSecretHash(username: string): string {
  const hmac = crypto.createHmac("SHA256", process.env.AUTH_COGNITO_SECRET!);
  hmac.update(username + process.env.AUTH_COGNITO_ID!);
  return hmac.digest("base64");
}

export async function POST(req: NextRequest) {
  const { email, password, name } = await req.json();

  if (!email || !password) {
    return NextResponse.json({ error: "Email and password are required" }, { status: 400 });
  }

  const client = new CognitoIdentityProviderClient({
    region: process.env.SES_REGION || "us-east-1",
  });

  try {
    const result = await client.send(
      new SignUpCommand({
        ClientId: process.env.AUTH_COGNITO_ID!,
        Username: email,
        Password: password,
        SecretHash: computeSecretHash(email),
        UserAttributes: [
          { Name: "email", Value: email },
          ...(name ? [{ Name: "name", Value: name }] : []),
        ],
      })
    );

    return NextResponse.json({
      success: true,
      userConfirmed: result.UserConfirmed,
      userSub: result.UserSub,
    });
  } catch (error: unknown) {
    const err = error as { name?: string; message?: string };
    if (err.name === "UsernameExistsException") {
      return NextResponse.json({ error: "An account with this email already exists" }, { status: 409 });
    }
    if (err.name === "InvalidPasswordException") {
      return NextResponse.json({ error: err.message || "Password does not meet requirements" }, { status: 400 });
    }
    return NextResponse.json({ error: err.message || "Signup failed" }, { status: 500 });
  }
}
