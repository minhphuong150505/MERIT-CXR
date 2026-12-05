import { useId } from "react";

export type PlaceholderVariant = "clear-chest" | "effusion-basal" | "devices-edema" | "upload" | string;

/**
 * A drawn, abstract stand-in for a chest radiograph. It is NOT an image of a patient and no
 * MIMIC-CXR pixel is used anywhere in this site. Variants only hint at what the case text says.
 */
export function XrayPlaceholder({
  variant,
  className = "",
  showCaption = true,
}: {
  variant: PlaceholderVariant;
  className?: string;
  showCaption?: boolean;
}) {
  const id = useId().replace(/:/g, "");
  const big = variant === "devices-edema";
  return (
    <figure className={`relative overflow-hidden rounded-xl bg-[#14191a] ${className}`}>
      <svg
        viewBox="0 0 320 320"
        className="block h-full w-full"
        role="img"
        aria-label="Illustrative drawing standing in for a chest X-ray. Not a real radiograph."
      >
        <defs>
          <radialGradient id={`${id}-bg`} cx="50%" cy="45%" r="70%">
            <stop offset="0%" stopColor="#3a4646" />
            <stop offset="70%" stopColor="#1a2122" />
            <stop offset="100%" stopColor="#101414" />
          </radialGradient>
          <radialGradient id={`${id}-lung`} cx="50%" cy="40%" r="65%">
            <stop offset="0%" stopColor="#0b0f10" stopOpacity="0.95" />
            <stop offset="100%" stopColor="#172021" stopOpacity="0.85" />
          </radialGradient>
          <linearGradient id={`${id}-fluid`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#c9d4d2" stopOpacity="0" />
            <stop offset="100%" stopColor="#c9d4d2" stopOpacity="0.55" />
          </linearGradient>
          <filter id={`${id}-blur`}>
            <feGaussianBlur stdDeviation="3" />
          </filter>
          <filter id={`${id}-soft`}>
            <feGaussianBlur stdDeviation="7" />
          </filter>
        </defs>
        <rect width="320" height="320" fill={`url(#${id}-bg)`} />
        {/* shoulders / soft tissue */}
        <path d="M20 120 C 60 60, 120 52, 160 60 C 200 52, 260 60, 300 120 L 320 320 L 0 320 Z" fill="#2c3637" opacity="0.7" filter={`url(#${id}-soft)`} />
        {/* lungs */}
        <path d="M150 78 C 120 70, 86 86, 74 130 C 62 176, 66 238, 82 262 C 104 270, 132 262, 148 250 Z" fill={`url(#${id}-lung)`} filter={`url(#${id}-blur)`} />
        <path d="M170 78 C 200 70, 234 86, 246 130 C 258 176, 254 238, 238 262 C 216 270, 188 262, 172 250 Z" fill={`url(#${id}-lung)`} filter={`url(#${id}-blur)`} />
        {/* ribs */}
        <g stroke="#9fb0ad" strokeOpacity="0.22" strokeWidth="5" fill="none" strokeLinecap="round" filter={`url(#${id}-blur)`}>
          {[100, 126, 152, 178, 204, 230].map((y) => (
            <g key={y}>
              <path d={`M152 ${y - 8} C 120 ${y - 14}, 92 ${y - 4}, 76 ${y + 14}`} />
              <path d={`M168 ${y - 8} C 200 ${y - 14}, 228 ${y - 4}, 244 ${y + 14}`} />
            </g>
          ))}
        </g>
        {/* spine + heart */}
        <rect x="150" y="60" width="20" height="240" rx="8" fill="#b9c6c3" opacity="0.28" filter={`url(#${id}-blur)`} />
        <ellipse cx={big ? 176 : 172} cy="214" rx={big ? 58 : 40} ry={big ? 44 : 36} fill="#c6d1cf" opacity="0.34" filter={`url(#${id}-soft)`} />
        {/* diaphragm */}
        <path d="M70 262 C 100 246, 136 248, 152 262 M168 262 C 186 246, 222 246, 250 262" stroke="#d5dedc" strokeOpacity="0.35" strokeWidth="6" fill="none" filter={`url(#${id}-blur)`} />
        {variant === "effusion-basal" ? (
          <path d="M70 226 C 96 218, 128 222, 148 232 L 148 262 C 120 270, 92 270, 72 262 Z" fill={`url(#${id}-fluid)`} filter={`url(#${id}-blur)`} />
        ) : null}
        {variant === "devices-edema" ? (
          <>
            <path d="M118 48 C 128 80, 140 110, 152 150 C 158 172, 160 188, 162 196" stroke="#f4f7f6" strokeOpacity="0.8" strokeWidth="2.2" fill="none" />
            <g fill="#e9efee" opacity="0.18" filter={`url(#${id}-soft)`}>
              <ellipse cx="116" cy="170" rx="34" ry="44" />
              <ellipse cx="206" cy="170" rx="34" ry="44" />
            </g>
          </>
        ) : null}
        {/* orientation marker, as on a real film */}
        <text x="290" y="34" fill="#e6ecea" fillOpacity="0.7" fontSize="16" fontFamily="ui-monospace, monospace" textAnchor="end">
          L
        </text>
      </svg>
      {showCaption ? (
        <figcaption className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/75 to-transparent px-3 pb-2.5 pt-8 text-[0.72rem] font-medium tracking-wide text-white">
          Illustrative drawing — not a radiograph
        </figcaption>
      ) : null}
    </figure>
  );
}
