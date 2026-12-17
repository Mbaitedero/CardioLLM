/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  // The Docker image (frontend/Dockerfile) sets NEXT_OUTPUT=standalone for a small self-contained
  // server. Normal "npm run dev" and "npm start" are unchanged.
  ...(process.env.NEXT_OUTPUT === "standalone" ? { output: "standalone" } : {}),
};
export default nextConfig;
