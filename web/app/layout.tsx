import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "DRISE",
  description: "Receipt and invoice parser you can self-host.",
};

// Only the 404 page renders through this layout; the landing page is public/index.html.
export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en">
      <body style={{ fontFamily: "system-ui, sans-serif", margin: 0, padding: 24, background: "#c3d7e5", color: "#141414" }}>
        {children}
      </body>
    </html>
  );
}
