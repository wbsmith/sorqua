import { HTMLAttributes } from "react";

interface CardProps extends HTMLAttributes<HTMLDivElement> {
  glow?: boolean;
}

export default function Card({
  glow = false,
  className = "",
  children,
  ...props
}: CardProps) {
  return (
    <div
      className={`rounded-xl border border-border bg-surface/50 backdrop-blur-sm p-6 transition-all duration-300 hover:border-border-hover ${
        glow ? "card-glow" : ""
      } ${className}`}
      {...props}
    >
      {children}
    </div>
  );
}
