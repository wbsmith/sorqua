import { ImageResponse } from "next/og";

export const runtime = "edge";
export const alt =
  "sorqua — Find the value thread across data, BI, and AI. Private models. Provable attribution.";
export const size = { width: 1200, height: 630 };
export const contentType = "image/png";

export default async function OG() {
  return new ImageResponse(
    (
      <div
        style={{
          width: "100%",
          height: "100%",
          display: "flex",
          flexDirection: "column",
          justifyContent: "space-between",
          padding: "80px",
          background:
            "linear-gradient(135deg, #0a0a0f 0%, #11131c 50%, #1a1530 100%)",
          fontFamily: "system-ui, sans-serif",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "16px" }}>
          <div
            style={{
              fontSize: "36px",
              fontWeight: 600,
              color: "#e4e4e7",
              letterSpacing: "-0.02em",
            }}
          >
            user<span style={{ color: "#a78bfa" }}>data</span>
          </div>
        </div>
        <div style={{ display: "flex", flexDirection: "column", gap: "24px" }}>
          <div
            style={{
              fontSize: "64px",
              fontWeight: 700,
              color: "#fafafa",
              letterSpacing: "-0.03em",
              lineHeight: 1.05,
              maxWidth: "900px",
            }}
          >
            Find the value thread in your data, BI, and AI.
          </div>
          <div
            style={{
              fontSize: "28px",
              color: "#a1a1aa",
              maxWidth: "900px",
              lineHeight: 1.3,
            }}
          >
            Private models on your infrastructure. Provable attribution end-to-end.
          </div>
        </div>
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            fontSize: "20px",
            color: "#71717a",
            fontFamily: "ui-monospace, monospace",
          }}
        >
          <div>sorqua.com</div>
          <div>Enterprise AI · Privacy-Enhancing Tech · Attribution</div>
        </div>
      </div>
    ),
    { ...size },
  );
}
