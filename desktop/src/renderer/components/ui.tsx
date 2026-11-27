import { useState, type ButtonHTMLAttributes, type ReactNode } from "react";
import { Check, Copy, Info, LoaderCircle, TriangleAlert } from "lucide-react";

export function cx(...parts: (string | false | null | undefined)[]) {
  return parts.filter(Boolean).join(" ");
}

/** White content card. */
export function Card({ className, children }: { className?: string; children: ReactNode }) {
  return <div className={cx("rounded-[var(--radius-card)] border border-line bg-white shadow-[0_1px_2px_rgba(15,31,26,0.04)]", className)}>{children}</div>;
}

/** The soft mint frame the reference puts around every white card and around the input bar. */
export function Halo({ className, children }: { className?: string; children: ReactNode }) {
  return <div className={cx("halo rounded-[28px] p-2.5 min-[1100px]:p-3.5", className)}>{children}</div>;
}

/** The large rounded main panel with the subtle green gradient. */
export function Panel({ className, children }: { className?: string; children: ReactNode }) {
  return <div className={cx("surface-main rounded-[var(--radius-panel)]", className)}>{children}</div>;
}

type BtnProps = ButtonHTMLAttributes<HTMLButtonElement> & { tone?: "brand" | "white" | "ghost" };
export function Button({ tone = "white", className, type = "button", ...rest }: BtnProps) {
  const tones = {
    brand: "bg-emerald-brand text-[#04281c] hover:bg-[#17d295] glow-brand",
    white: "bg-white text-ink border border-line hover:bg-mint-100",
    ghost: "text-ink hover:bg-white/70"
  } as const;
  return (
    <button
      {...rest}
      type={type}
      className={cx("inline-flex items-center justify-center gap-2 rounded-full px-4 py-2 text-sm font-semibold transition-colors disabled:opacity-50 disabled:shadow-none", tones[tone], className)}
    />
  );
}

/** Top-navigation pill. */
export function Pill({ active, children, onClick }: { active?: boolean; children: ReactNode; onClick?: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-current={active ? "page" : undefined}
      className={cx(
        "rounded-full px-4 py-2 text-sm font-medium transition-colors min-[1100px]:px-5 min-[1100px]:py-2.5 min-[1100px]:text-[15px]",
        active ? "bg-[#cdeedd] font-semibold text-ink" : "text-[#2c4139] hover:bg-white/60"
      )}
    >
      {children}
    </button>
  );
}

/** Tab in the result card (the reference's HTML / CSS / JS strip). */
export function Tab({ active, children, onClick, id, controls }: { active?: boolean; children: ReactNode; onClick?: () => void; id?: string; controls?: string }) {
  return (
    <button
      type="button"
      role="tab"
      id={id}
      aria-selected={!!active}
      aria-controls={controls}
      tabIndex={active ? 0 : -1}
      onClick={onClick}
      className={cx(
        "whitespace-nowrap rounded-lg px-3.5 py-1.5 text-sm transition-colors min-[1100px]:px-4",
        active ? "bg-emerald-brand font-semibold text-[#04281c]" : "font-medium text-ink hover:bg-mint-100"
      )}
    >
      {children}
    </button>
  );
}

/** Plain toggle chip for non-tablist use. */
export function Chip({ active, children, onClick }: { active?: boolean; children: ReactNode; onClick?: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={!!active}
      className={cx("rounded-lg px-4 py-1.5 text-sm font-semibold transition-colors", active ? "bg-emerald-brand text-[#04281c]" : "text-ink hover:bg-mint-100")}
    >
      {children}
    </button>
  );
}

export function CopyButton({ text, label = "Copy", className }: { text: string | (() => string); label?: string; className?: string }) {
  const [state, setState] = useState<"idle" | "done" | "failed">("idle");
  return (
    <button
      type="button"
      aria-label={label}
      className={cx("inline-flex items-center gap-2 rounded-md px-1.5 py-1 text-sm font-medium text-ink transition-colors hover:text-emerald-ink", className)}
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(typeof text === "function" ? text() : text);
          setState("done");
        } catch {
          setState("failed");
        }
        setTimeout(() => setState("idle"), 1600);
      }}
    >
      {state === "done" ? <Check size={16} aria-hidden /> : <Copy size={16} aria-hidden />}
      <span aria-live="polite">{state === "done" ? "Copied" : state === "failed" ? "Copy unavailable" : label}</span>
    </button>
  );
}

export function Stat({ label, value, hint }: { label: string; value: ReactNode; hint?: string }) {
  return (
    <div className="rounded-xl bg-mint-50 px-4 py-3">
      <div className="text-xs font-medium text-muted">{label}</div>
      <div className="mt-1 text-xl font-semibold tracking-tight">{value}</div>
      {hint && <div className="mt-0.5 text-xs text-muted">{hint}</div>}
    </div>
  );
}

/** Horizontal bar used for the model score, base composition and batch progress. */
export function Bar({ value, tone = "brand", label }: { value: number; tone?: "brand" | "muted"; label?: string }) {
  const pct = Math.max(0, Math.min(1, value)) * 100;
  return (
    <div role="img" aria-label={label ?? `${pct.toFixed(1)} percent`} className="h-2.5 w-full overflow-hidden rounded-full bg-mint-200">
      <div className={cx("h-full rounded-full transition-[width] duration-300", tone === "brand" ? "bg-emerald-brand" : "bg-mint-300")} style={{ width: `${pct}%` }} />
    </div>
  );
}

export type EngineTone = "stopped" | "starting" | "ready" | "error";
export function StatusDot({ state, className }: { state: EngineTone; className?: string }) {
  const tone = state === "ready" ? "bg-emerald-deep" : state === "error" ? "bg-danger" : state === "starting" ? "bg-amber-500 anim-pulse" : "bg-[#9db3aa]";
  return <span aria-hidden className={cx("inline-block h-2.5 w-2.5 shrink-0 rounded-full", tone, className)} />;
}

export function Spinner({ size = 16, className }: { size?: number; className?: string }) {
  return <LoaderCircle aria-hidden size={size} className={cx("anim-spin", className)} />;
}

/** Inline message. Errors use role="alert"; others are polite live regions without role=status (the Batch view owns that role). */
export function Notice({ tone = "info", children, action, className }: { tone?: "info" | "warn" | "error"; children: ReactNode; action?: ReactNode; className?: string }) {
  const styles = {
    info: "bg-white/80 text-ink border-line",
    warn: "bg-amber-50 text-amber-950 border-amber-200",
    error: "bg-red-50 text-red-950 border-red-200"
  } as const;
  const Icon = tone === "info" ? Info : TriangleAlert;
  return (
    <div
      role={tone === "error" ? "alert" : undefined}
      aria-live={tone === "error" ? undefined : "polite"}
      className={cx("flex items-start gap-3 rounded-2xl border px-4 py-3 text-sm", styles[tone], className)}
    >
      <Icon size={18} aria-hidden className={cx("mt-0.5 shrink-0", tone === "error" ? "text-danger" : tone === "warn" ? "text-amber-700" : "text-emerald-ink")} />
      <div className="min-w-0 flex-1 leading-relaxed">{children}</div>
      {action && <div className="shrink-0">{action}</div>}
    </div>
  );
}

export function EmptyState({ icon, title, children, action }: { icon: ReactNode; title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="mx-auto flex max-w-md flex-col items-center px-4 py-10 text-center [@media(max-height:720px)]:py-3">
      <div className="grid h-14 w-14 place-items-center rounded-full bg-emerald-brand text-[#04281c] glow-brand">{icon}</div>
      <h2 className="mt-5 text-xl font-semibold tracking-tight">{title}</h2>
      {children && <div className="mt-2 text-sm leading-relaxed text-muted">{children}</div>}
      {action && <div className="mt-5">{action}</div>}
    </div>
  );
}

/** Page heading for the non-chat views. */
export function ViewHeader({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="flex flex-wrap items-center gap-2.5">
      <h1 className="mr-auto text-xl font-semibold tracking-tight">{title}</h1>
      {children}
    </div>
  );
}

const BASE_COLOR: Record<string, string> = { A: "text-emerald-ink", C: "text-[#1d4ed8]", G: "text-[#a16207]", T: "text-danger" };
/** DNA text with per-base colour, like the syntax colouring in the reference's code card. Letters stay visible, so colour is not the only cue. */
export function SeqText({ seq }: { seq: string }) {
  if (seq.length > 400) return <>{seq}</>;
  return <>{Array.from(seq).map((c, i) => <span key={i} className={BASE_COLOR[c]}>{c}</span>)}</>;
}

export const RESEARCH_NOTICE ="Research use only. Not a medical diagnostic device.";
