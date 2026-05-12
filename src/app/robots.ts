import type { MetadataRoute } from "next";

const BASE_URL = process.env.NEXT_PUBLIC_SITE_URL ?? "https://sorqua.com";

const DISALLOW = [
  "/api/",
  "/dashboard/",
  "/login",
  "/signup",
  "/onboarding",
  "/forgot-password",
  "/auth-error",
];

export default function robots(): MetadataRoute.Robots {
  return {
    rules: [{ userAgent: "*", allow: "/", disallow: DISALLOW }],
    sitemap: `${BASE_URL}/sitemap.xml`,
    host: BASE_URL,
  };
}
