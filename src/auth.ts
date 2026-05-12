import NextAuth from "next-auth";
import Credentials from "next-auth/providers/credentials";
import {
  CognitoIdentityProviderClient,
  InitiateAuthCommand,
} from "@aws-sdk/client-cognito-identity-provider";
import crypto from "crypto";

function computeSecretHash(username: string): string {
  const hmac = crypto.createHmac("SHA256", process.env.AUTH_COGNITO_SECRET!);
  hmac.update(username + process.env.AUTH_COGNITO_ID!);
  return hmac.digest("base64");
}

const INACTIVITY_TIMEOUT_MS = 15 * 60 * 1000; // 15 minutes

export const { handlers, signIn, signOut, auth } = NextAuth({
  secret: process.env.AUTH_SECRET || (process.env.NODE_ENV === "development" ? "dev-secret-do-not-use-in-production" : undefined),
  trustHost: true,
  session: {
    strategy: "jwt",
    maxAge: 3600, // 1 hour absolute ceiling
  },
  providers: [
    Credentials({
      credentials: {
        email: { label: "Email", type: "email" },
        password: { label: "Password", type: "password" },
      },
      async authorize(credentials) {
        const email = credentials?.email as string;
        const password = credentials?.password as string;
        if (!email || !password) return null;

        const client = new CognitoIdentityProviderClient({
          region: process.env.SES_REGION || "us-east-1",
        });

        try {
          const response = await client.send(
            new InitiateAuthCommand({
              AuthFlow: "USER_PASSWORD_AUTH",
              ClientId: process.env.AUTH_COGNITO_ID!,
              AuthParameters: {
                USERNAME: email,
                PASSWORD: password,
                SECRET_HASH: computeSecretHash(email),
              },
            })
          );

          const idToken = response.AuthenticationResult?.IdToken;
          if (!idToken) return null;

          const payload = JSON.parse(
            Buffer.from(idToken.split(".")[1], "base64").toString()
          );

          return {
            id: payload.sub,
            email: payload.email,
            name: payload.name || payload.email?.split("@")[0],
            role: payload["cognito:groups"]?.includes("admin")
              ? "admin"
              : "user",
          };
        } catch {
          return null;
        }
      },
    }),
  ],
  pages: {
    signIn: "/login",
    error: "/auth-error",
  },
  callbacks: {
    async jwt({ token, user }) {
      if (user) {
        token.sub = user.id as string;
        token.email = user.email as string;
        token.name = user.name as string;
        token.role = (user as Record<string, unknown>).role as string;
        token.lastActivity = Date.now();
      }

      // Sliding inactivity window: expire after 15 min of no server-side calls
      if (token.lastActivity) {
        const elapsed = Date.now() - (token.lastActivity as number);
        if (elapsed > INACTIVITY_TIMEOUT_MS) {
          // Return empty token to force re-login
          return {} as typeof token;
        }
        token.lastActivity = Date.now();
      }

      return token;
    },
    async session({ session, token }) {
      if (session.user) {
        session.user.id = token.sub as string;
        session.user.role = token.role as string;
        session.user.email = token.email as string;
        session.user.name = token.name as string;
      }
      return session;
    },
  },
});
