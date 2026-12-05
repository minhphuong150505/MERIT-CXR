import type { ReactNode, SVGProps } from "react";

type IconProps = SVGProps<SVGSVGElement> & { title?: string };

function Base({ title, children, ...props }: IconProps & { children: ReactNode }) {
  return (
    <svg
      viewBox="0 0 20 20"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.7}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden={title ? undefined : true}
      role={title ? "img" : undefined}
      width="1em"
      height="1em"
      {...props}
    >
      {title ? <title>{title}</title> : null}
      {children}
    </svg>
  );
}

export const PlusCircle = (p: IconProps) => (
  <Base {...p}>
    <circle cx="10" cy="10" r="7.25" />
    <path d="M10 6.75v6.5M6.75 10h6.5" />
  </Base>
);

export const MinusCircle = (p: IconProps) => (
  <Base {...p}>
    <circle cx="10" cy="10" r="7.25" />
    <path d="M6.75 10h6.5" />
  </Base>
);

export const QuestionCircle = (p: IconProps) => (
  <Base {...p}>
    <circle cx="10" cy="10" r="7.25" />
    <path d="M8.1 8.1a2 2 0 0 1 3.85.75c0 1.35-1.95 1.8-1.95 3" />
    <path d="M10 14.4h.01" strokeWidth={2.2} />
  </Base>
);

export const ArrowRight = (p: IconProps) => (
  <Base {...p}>
    <path d="M4 10h11.5M11 5.5 15.5 10 11 14.5" />
  </Base>
);

export const ArrowDown = (p: IconProps) => (
  <Base {...p}>
    <path d="M10 4v11.5M5.5 11 10 15.5 14.5 11" />
  </Base>
);

export const Upload = (p: IconProps) => (
  <Base {...p}>
    <path d="M10 13V3.75M6.25 7.5 10 3.75l3.75 3.75" />
    <path d="M3.75 12.5v2a1.75 1.75 0 0 0 1.75 1.75h9a1.75 1.75 0 0 0 1.75-1.75v-2" />
  </Base>
);

export const Lock = (p: IconProps) => (
  <Base {...p}>
    <rect x="4.25" y="8.75" width="11.5" height="8" rx="1.75" />
    <path d="M6.75 8.75V6.5a3.25 3.25 0 0 1 6.5 0v2.25" />
  </Base>
);

export const Alert = (p: IconProps) => (
  <Base {...p}>
    <path d="M10 3.25 17.25 16H2.75L10 3.25Z" />
    <path d="M10 8.25v3.5M10 13.9h.01" strokeWidth={2} />
  </Base>
);

export const Info = (p: IconProps) => (
  <Base {...p}>
    <circle cx="10" cy="10" r="7.25" />
    <path d="M10 9.25v4.25M10 6.6h.01" strokeWidth={2} />
  </Base>
);

export const Sort = (p: IconProps) => (
  <Base {...p}>
    <path d="M6.5 4v12M3.75 6.75 6.5 4l2.75 2.75M13.5 16V4M10.75 13.25 13.5 16l2.75-2.75" />
  </Base>
);

export const Github = (p: IconProps) => (
  <svg viewBox="0 0 16 16" fill="currentColor" aria-hidden width="1em" height="1em" {...p}>
    <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8Z" />
  </svg>
);

export const Menu = (p: IconProps) => (
  <Base {...p}>
    <path d="M3.5 6h13M3.5 10h13M3.5 14h13" />
  </Base>
);

export const Close = (p: IconProps) => (
  <Base {...p}>
    <path d="m5 5 10 10M15 5 5 15" />
  </Base>
);

export const Refresh = (p: IconProps) => (
  <Base {...p}>
    <path d="M15.75 9.25a5.75 5.75 0 1 0-1.7 4.6M15.75 4.5v4.75H11" />
  </Base>
);
