"use client";

import { useState } from "react";
import { Database, Layers, Bot, Link2, ShieldCheck, Sparkles } from "lucide-react";
import Card from "@/components/ui/Card";

const iconMap = {
  Database, Layers, Bot, Link2, ShieldCheck, Sparkles,
} as const;

export type IconName = keyof typeof iconMap;

interface FlipCardProps {
  icon: IconName;
  title: string;
  description: string;
  flippedIcon: IconName;
  flippedTitle: string;
  flippedDescription: string;
}

export default function FlipCard({
  icon,
  title,
  description,
  flippedIcon,
  flippedTitle,
  flippedDescription,
}: FlipCardProps) {
  const [hovered, setHovered] = useState(false);
  const Icon = iconMap[icon];
  const FlippedIcon = iconMap[flippedIcon];

  return (
    <div
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
      className="cursor-default h-full"
    >
      <Card glow className="relative overflow-hidden h-full">
        <div className="grid grid-cols-1 grid-rows-1">
          <div
            className={`col-start-1 row-start-1 transition-opacity duration-200 ease-out ${
              hovered ? "opacity-0" : "opacity-100"
            }`}
            aria-hidden={hovered}
          >
            <Icon className="w-10 h-10 text-text-muted mb-4" />
            <h3 className="text-xl font-semibold mb-2">{title}</h3>
            <p className="text-text-secondary">{description}</p>
          </div>
          <div
            className={`col-start-1 row-start-1 transition-opacity duration-200 ease-out ${
              hovered ? "opacity-100" : "opacity-0"
            }`}
            aria-hidden={!hovered}
          >
            <FlippedIcon className="w-10 h-10 text-secondary mb-4" />
            <h3 className="text-xl font-semibold mb-2 text-secondary">
              {flippedTitle}
            </h3>
            <p className="text-text-secondary">{flippedDescription}</p>
          </div>
        </div>
      </Card>
    </div>
  );
}
