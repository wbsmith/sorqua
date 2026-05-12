"use client";

import { useEffect, useState } from "react";

const bylines = [
  {
    headline: "Know your data.",
    sub: "See what's being tracked, and how it's used.",
  },
  {
    headline: "Protect your data.",
    sub: "Explicitly control what is shared.",
  },
  {
    headline: "Optimize your data.",
    sub: "Get real value — on your terms.",
  },
  {
    headline: "Make your data an asset, not a liability.",
  },
];

export default function RotatingBylines() {
  const [index, setIndex] = useState(0);
  const [visible, setVisible] = useState(true);

  useEffect(() => {
    const interval = setInterval(() => {
      setVisible(false);
      setTimeout(() => {
        setIndex((prev) => (prev + 1) % bylines.length);
        setVisible(true);
      }, 500);
    }, 3500);

    return () => clearInterval(interval);
  }, []);

  const current = bylines[index];
  const isFinal = !current.sub;

  return (
    <div className="h-24 sm:h-28 flex items-center justify-center">
      <div
        className={`text-center transition-all duration-500 ease-in-out ${
          visible ? "opacity-100 translate-y-0" : "opacity-0 translate-y-2"
        }`}
      >
        <p
          className={`text-lg sm:text-2xl font-medium ${
            isFinal ? "gradient-text-green" : "text-text-secondary"
          }`}
        >
          {current.headline}
        </p>
        {current.sub && (
          <p className="text-lg sm:text-2xl font-medium text-primary mt-1">
            {current.sub}
          </p>
        )}
      </div>
    </div>
  );
}
