import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  devIndicators: false,
  async redirects() {
    return [
      { source: "/solutions/enterprises", destination: "/solutions/enterprise", permanent: true },
      { source: "/solutions/individuals", destination: "/solutions/personal", permanent: true },
    ];
  },
  env: {
    AUTH_SECRET: process.env.AUTH_SECRET,
    AUTH_COGNITO_ID: process.env.AUTH_COGNITO_ID,
    AUTH_COGNITO_SECRET: process.env.AUTH_COGNITO_SECRET,
    AUTH_COGNITO_ISSUER: process.env.AUTH_COGNITO_ISSUER,
    SES_ACCESS_KEY_ID: process.env.SES_ACCESS_KEY_ID,
    SES_SECRET_ACCESS_KEY: process.env.SES_SECRET_ACCESS_KEY,
    SES_REGION: process.env.SES_REGION,
    DYNAMODB_TABLE: process.env.DYNAMODB_TABLE,
    HIBP_API_KEY: process.env.HIBP_API_KEY,
    TOKEN_ENCRYPTION_KEY: process.env.TOKEN_ENCRYPTION_KEY,
  },
};

export default nextConfig;
