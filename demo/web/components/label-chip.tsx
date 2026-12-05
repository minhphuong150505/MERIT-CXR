import type { Label } from "@/lib/findings";
import { LABEL_TEXT } from "@/lib/findings";
import { MinusCircle, PlusCircle, QuestionCircle } from "./icons";

const STYLES: Record<Label, string> = {
  positive: "bg-pos-bg text-pos ring-pos-line",
  negative: "bg-neg-bg text-neg ring-neg-line",
  uncertain: "bg-unc-bg text-unc ring-unc-line",
};

const ICONS: Record<Label, typeof PlusCircle> = {
  positive: PlusCircle,
  negative: MinusCircle,
  uncertain: QuestionCircle,
};

/** A three-class label: colour, icon AND word, so it reads without colour. */
export function LabelChip({ label, size = "md" }: { label: Label; size?: "sm" | "md" }) {
  const Icon = ICONS[label];
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full font-medium ring-1 ring-inset ${STYLES[label]} ${
        size === "sm" ? "px-2 py-0.5 text-xs" : "px-2.5 py-1 text-[0.8125rem]"
      }`}
    >
      <Icon className={size === "sm" ? "size-3.5" : "size-4"} />
      {LABEL_TEXT[label]}
    </span>
  );
}
