import { NextResponse } from "next/server";
import { auth } from "@/auth";
import {
  CognitoIdentityProviderClient,
  ListUsersCommand,
} from "@aws-sdk/client-cognito-identity-provider";

function getUserPoolId(): string {
  const issuer = process.env.AUTH_COGNITO_ISSUER!;
  return issuer.split("/").pop()!;
}

export async function GET() {
  const session = await auth();
  if (!session?.user || session.user.role !== "admin") {
    return NextResponse.json({ error: "Forbidden" }, { status: 403 });
  }

  try {
    const client = new CognitoIdentityProviderClient({
      region: process.env.SES_REGION || "us-east-1",
      credentials: {
        accessKeyId: process.env.SES_ACCESS_KEY_ID!,
        secretAccessKey: process.env.SES_SECRET_ACCESS_KEY!,
      },
    });

    const userPoolId = getUserPoolId();
    const users: Array<{
      sub: string;
      email: string;
      name: string;
      status: string;
      enabled: boolean;
      created: string;
    }> = [];

    let paginationToken: string | undefined;
    do {
      const response = await client.send(
        new ListUsersCommand({
          UserPoolId: userPoolId,
          PaginationToken: paginationToken,
        })
      );

      for (const user of response.Users || []) {
        const attrs: Record<string, string> = {};
        for (const attr of user.Attributes || []) {
          if (attr.Name && attr.Value) {
            attrs[attr.Name] = attr.Value;
          }
        }

        users.push({
          sub: attrs.sub || "",
          email: attrs.email || user.Username || "",
          name: attrs.name || attrs.email?.split("@")[0] || user.Username || "",
          status: user.UserStatus || "UNKNOWN",
          enabled: user.Enabled ?? true,
          created: user.UserCreateDate?.toISOString() || "",
        });
      }

      paginationToken = response.PaginationToken;
    } while (paginationToken);

    return NextResponse.json({ users });
  } catch (error) {
    console.error("List users error:", error);
    return NextResponse.json(
      { error: "Failed to list users" },
      { status: 500 }
    );
  }
}
