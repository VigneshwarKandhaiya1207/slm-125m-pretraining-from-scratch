import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "legal-slm-125m-base · 125M legal/financial LM",
  description:
    "A 125M-parameter Llama SLM pretrained from scratch on legal & financial text. Val perplexity 10.67. Interactive demo + full training details.",
  openGraph: {
    title: "legal-slm-125m-base",
    description:
      "125M legal/financial small language model — val perplexity 10.67, trained for ~$8. Try it live.",
    type: "website",
  },
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
