import { ETHICS_URL } from "@/lib/site";
import { Info } from "./icons";

/** Persistent on every page: this is a research prototype, not a medical device. */
export function DisclaimerBanner() {
  return (
    <div className="border-b border-unc-line bg-unc-bg text-unc">
      <p className="mx-auto flex max-w-6xl items-start gap-2 px-5 py-2 text-[0.8125rem] leading-5 sm:items-center sm:px-8">
        <Info className="mt-0.5 size-4 shrink-0 sm:mt-0" />
        <span>
          <strong className="font-semibold">Research prototype — not a medical device.</strong>{" "}
          Not for clinical use. Do not upload identifiable patient images.{" "}
          <a
            href={ETHICS_URL}
            className="font-medium underline decoration-from-font underline-offset-2 hover:no-underline"
          >
            Read the ethics statement
          </a>
          .
        </span>
      </p>
    </div>
  );
}
