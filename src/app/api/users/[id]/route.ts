import { NextRequest, NextResponse } from "next/server";
import { auth } from "@/auth";
import {
  CognitoIdentityProviderClient,
  AdminDeleteUserCommand,
  AdminResetUserPasswordCommand,
  AdminDisableUserCommand,
  AdminEnableUserCommand,
} from "@aws-sdk/client-cognito-identity-provider";

function getUserPoolId(): string {
  const issuer = process.env.AUTH_COGNITO_ISSUER!;
  return issuer.split("/").pop()!;
}

export async function DELETE(
  _request: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  const session = await auth();
  if (!session?.user || session.user.role !== "admin") {
    return NextResponse.json({ error: "Forbidden" }, { status: 403 });
  }

  try {
    const { id } = await params;
    const client = new CognitoIdentityProviderClient({
      region: process.env.SES_REGION || "us-east-1",
      credentials: {
        accessKeyId: process.env.SES_ACCESS_KEY_ID!,
        secretAccessKey: process.env.SES_SECRET_ACCESS_KEY!,
      },
    });

    await client.send(
      new AdminDeleteUserCommand({
        UserPoolId: getUserPoolId(),
        Username: id,
      })
    );

    return NextResponse.json({ success: true });
  } catch (error) {
    console.error("Delete user error:", error);
    return NextResponse.json(
      { error: "Failed to delete user" },
      { status: 500 }
    );
  }
}

export async function PATCH(
  request: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  const session = await auth();
  if (!session?.user || session.user.role !== "admin") {
    return NextResponse.json({ error: "Forbidden" }, { status: 403 });
  }

  try {
    const { id } = await params;
    const { action } = await request.json();
    const client = new CognitoIdentityProviderClient({
      region: process.env.SES_REGION || "us-east-1",
      credentials: {
        accessKeyId: process.env.SES_ACCESS_KEY_ID!,
        secretAccessKey: process.env.SES_SECRET_ACCESS_KEY!,
      },
    });
    const userPoolId = getUserPoolId();

    switch (action) {
      case "reset-password":
        await client.send(
          new AdminResetUserPasswordCommand({
            UserPoolId: userPoolId,
            Username: id,
          })
        );
        return NextResponse.json({ success: true, message: "Password reset email sent" });

      case "disable":
        await client.send(
          new AdminDisableUserCommand({
            UserPoolId: userPoolId,
            Username: id,
          })
        );
        return NextResponse.json({ success: true, message: "User disabled" });

      case "enable":
        await client.send(
          new AdminEnableUserCommand({
            UserPoolId: userPoolId,
            Username: id,
          })
        );
        return NextResponse.json({ success: true, message: "User enabled" });

      default:
        return NextResponse.json({ error: "Invalid action" }, { status: 400 });
    }
  } catch (error) {
    console.error("User action error:", error);
    return NextResponse.json(
      { error: "Failed to perform action" },
      { status: 500 }
    );
  }
}
