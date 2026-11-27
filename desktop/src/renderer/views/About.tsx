import { useEffect, useState, type ReactNode } from "react";
import { Compass, History, ShieldCheck, WifiOff } from "lucide-react";
import { Card, Halo, RESEARCH_NOTICE, ViewHeader } from "../components/ui";

function Section({ icon, title, children }: { icon: ReactNode; title: string; children: ReactNode }) {
  return (
    <Halo>
      <Card className="space-y-3 p-5">
        <div className="flex items-center gap-3 font-semibold">
          <span className="grid h-9 w-9 place-items-center rounded-full bg-mint-200 text-emerald-ink">{icon}</span>
          {title}
        </div>
        {children}
      </Card>
    </Halo>
  );
}

const list = "list-disc space-y-1.5 pl-5 text-sm leading-relaxed text-muted";

export function About() {
  const [info, setInfo] = useState<{ version: string; platform: string; arch: string; offlineGuard: boolean } | null>(null);
  useEffect(() => { void window.genelens.appInfo().then(setInfo); }, []);
  return (
    <div className="h-full overflow-y-auto px-4 py-6 min-[1100px]:px-8">
      <div className="max-w-3xl space-y-4">
        <ViewHeader title="Privacy, scope and limitations" />
        <Section icon={<WifiOff size={18} aria-hidden />} title="Fully local">
          <ul className={list}>
            <li>Sequences are processed by a model running on this computer. They are never sent to any server.</li>
            <li>The app window is blocked from all non-local network requests; the inference engine listens only on 127.0.0.1 with a per-run key.</li>
            <li>There is no telemetry, analytics, crash upload or cloud fallback. Models are imported from files you choose.</li>
          </ul>
        </Section>
        <Section icon={<Compass size={18} aria-hidden />} title="What GeneLens is / is not">
          <div className="grid gap-4 min-[820px]:grid-cols-2">
            <div>
              <h3 className="text-sm font-semibold">GeneLens is</h3>
              <ul className={list}>
                <li>A specialist research tool for exploring promoter-like sequence: one fine-tuned model that does one job, entirely on this computer.</li>
                <li>A direct, precise tool for someone exploring genomics, not a competitor to general-purpose language models.</li>
                <li>A prototype of a long-sequence pipeline: the Scan view already cuts sequences of any length into the 70 bp windows the model was trained on.</li>
              </ul>
            </div>
            <div>
              <h3 className="text-sm font-semibold">GeneLens is not</h3>
              <ul className={list}>
                <li>A general assistant or chatbot.</li>
                <li>A diagnostic: it says nothing about disease, variants or measured promoter activity.</li>
                <li>Validated on whole genomes: scan results are untested at that scale and expect many false positives.</li>
              </ul>
            </div>
          </div>
          <div>
            <h3 className="text-sm font-semibold">Roadmap <span className="rounded-full bg-amber-100 px-2 py-0.5 text-xs font-semibold text-amber-900">planned, not implemented</span></h3>
            <ul className={list}>
              <li>A genome-scale scanning pipeline (the Scan view is the prototype; it is CPU-bound and capped at 100,000 windows per scan).</li>
              <li>GPU acceleration.</li>
              <li>More tasks, such as transcription-factor binding, splice sites and epigenetic marks, in a multi-task model that is under evaluation.</li>
              <li>A calibrated long-range model.</li>
            </ul>
          </div>
        </Section>
        <Section icon={<ShieldCheck size={18} aria-hidden />} title="What the model is, and is not">
          <ul className={list}>
            <li>A Qwen3-4B-Base model fine-tuned with LoRA on one benchmark task: binary human core-promoter classification of 70 bp windows (GUE prom_core_all).</li>
            <li>Two input formats exist for that task. v1 reads the DNA as one raw string; v2 reads one token per base ("A C G T ...") and scored higher on the benchmark in every seed (see Benchmarks for the measured numbers, intervals and limits). A model only works with the format it was trained with, so the app ties the format to each model file and shows it in the Model manager.</li>
            <li>v2 costs more time per window, and it degrades more than v1 on input that is not 70 bp. It was trained on a different GPU type than v1; the Benchmarks view shows what a hardware-matched control found.</li>
            <li>The score is a two-way next-token preference, not a calibrated probability, and not experimental evidence of promoter activity.</li>
            <li>Inputs that are not 70 bp are out of the training distribution. Reverse complements are scored separately because strand invariance is not assumed.</li>
            <li>Benchmark windows are not independent of the training windows (shared local sequence), so reported scores are in-distribution scores.</li>
            <li>GC %, composition and reverse complement are deterministic calculations, separate from the model.</li>
          </ul>
          <p className="text-sm font-semibold">{RESEARCH_NOTICE}</p>
        </Section>
        <Section icon={<History size={18} aria-hidden />} title="Recent history">
          <ul className={list}>
            <li>The Recent list in the sidebar is saved in this app's local storage on this device only, and holds only the sequences you submitted (up to 50).</li>
            <li>Use Clear history in the sidebar to delete it. Nothing in it is exported or transmitted.</li>
          </ul>
        </Section>
        {info && <p className="px-1 text-xs text-muted">GeneLens {info.version} · {info.platform}/{info.arch} · offline guard {info.offlineGuard ? "on" : "off"}</p>}
      </div>
    </div>
  );
}
