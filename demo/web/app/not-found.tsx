import Link from "next/link";

export default function NotFound() {
  return (
    <div className="mx-auto grid max-w-6xl place-items-center px-5 py-28 text-center sm:px-8">
      <p className="font-mono text-sm text-accent">404</p>
      <h1 className="mt-3 font-display text-4xl font-medium text-ink">This page does not exist</h1>
      <Link href="/" className="mt-8 rounded-lg bg-accent px-5 py-3 text-sm font-semibold text-paper hover:bg-accent-hover">
        Back to the start
      </Link>
    </div>
  );
}
