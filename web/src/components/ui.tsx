import { AlertTriangle, Database, FlaskConical, HelpCircle, Inbox, Pencil, RotateCw } from 'lucide-react';
import { Component, useId, useState, type ReactNode } from 'react';
import type { Loaded } from '../lib/api';

/** The three kinds of data in the studio always carry one of these labels. */
export type Source = 'recorded' | 'simulated' | 'illustrative';
const SOURCE = {
  recorded: [Database, 'Recorded', 'From an original training or evaluation record.'],
  simulated: [FlaskConical, 'Simulated', 'Produced for this studio: original, hash-checked weights run in the project’s simulator, or the lab’s own small experiment.'],
  illustrative: [Pencil, 'Illustrative', 'A teaching aid computed from a formula. Not experiment data.'],
} as const;
export function SourceTag({ kind, children }: { kind: Source; children?: ReactNode }) {
  const [Icon, label, help] = SOURCE[kind];
  return (
    <span className="inline-flex items-center gap-1.5 text-xs font-medium text-muted" title={help}>
      <Icon size={13} aria-hidden /> {children ?? label}
    </span>
  );
}

export function PageHead({ title, children, aside }: { title: string; children?: ReactNode; aside?: ReactNode }) {
  return (
    <header className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div>
        <h1>{title}</h1>
        {children && <p className="prose-body mt-2">{children}</p>}
      </div>
      {aside}
    </header>
  );
}

export function Section({ title, note, source, children, actions, className = '' }: {
  title: string; note?: ReactNode; source?: Source; children: ReactNode; actions?: ReactNode; className?: string;
}) {
  return (
    <section className={`mt-10 ${className}`}>
      <div className="mb-3 flex flex-wrap items-end justify-between gap-x-6 gap-y-2">
        <div>
          <div className="flex flex-wrap items-baseline gap-x-3"><h2>{title}</h2>{source && <SourceTag kind={source} />}</div>
          {note && <p className="prose-body mt-1 text-sm">{note}</p>}
        </div>
        {actions && <div className="flex flex-wrap gap-2">{actions}</div>}
      </div>
      {children}
    </section>
  );
}

export function Help({ text, label }: { text: string; label: string }) {
  const id = useId();
  const [open, set] = useState(false);
  return (
    <span className="relative inline-flex">
      <button type="button" className="p-0.5 text-muted hover:text-ink" aria-label={`About ${label}`} aria-describedby={open ? id : undefined}
        onMouseEnter={() => set(true)} onMouseLeave={() => set(false)} onFocus={() => set(true)} onBlur={() => set(false)}
        onKeyDown={(e) => e.key === 'Escape' && set(false)}>
        <HelpCircle size={14} aria-hidden />
      </button>
      {open && <span role="tooltip" id={id} className="absolute top-full left-1/2 z-40 mt-1 w-56 -translate-x-1/2 rounded-md border border-line bg-panel p-2.5 text-left text-xs leading-relaxed font-normal text-ink shadow-lg">{text}</span>}
    </span>
  );
}

export function Loading({ label = 'Loading records', height = 240 }: { label?: string; height?: number }) {
  return <div role="status" className="panel flex animate-pulse items-center justify-center text-sm text-muted" style={{ height }}>{label}…</div>;
}
export function Failure({ message, retry }: { message: string; retry?: () => void }) {
  return (
    <div role="alert" className="panel flex flex-wrap items-center gap-3 p-4 text-sm">
      <AlertTriangle size={18} className="text-[var(--bad)]" aria-hidden />
      <span className="flex-1">{message}</span>
      {retry && <button className="btn" onClick={retry}><RotateCw size={14} aria-hidden /> Try again</button>}
    </div>
  );
}
export function Empty({ children }: { children: ReactNode }) {
  return <div className="panel flex items-center justify-center gap-2 p-8 text-center text-sm text-muted"><Inbox size={16} aria-hidden /> {children}</div>;
}
export function Load<T>({ from, height, children }: { from: Loaded<T>; height?: number; children: (data: T) => ReactNode }) {
  if (from.error) return <Failure message={from.error} retry={from.retry} />;
  return from.data ? <>{children(from.data)}</> : <Loading height={height} />;
}

export function Select({ label, value, onChange, options, className = '' }: {
  label: string; value: string; onChange: (v: string) => void; options: readonly (readonly [string, string])[]; className?: string;
}) {
  return (
    <label className={`block text-xs font-medium text-muted ${className}`}>
      <span className="mb-1 block">{label}</span>
      <select className="field text-ink" value={value} onChange={(e) => onChange(e.target.value)}>
        {options.map(([v, t]) => <option key={v} value={v}>{t}</option>)}
      </select>
    </label>
  );
}
export function Range({ label, value, onChange, min, max, step, format = String }: {
  label: string; value: number; onChange: (v: number) => void; min: number; max: number; step: number; format?: (v: number) => string;
}) {
  return (
    <label className="block text-xs font-medium text-muted">
      <span className="mb-1 flex justify-between gap-2"><span>{label}</span><span className="font-mono text-ink">{format(value)}</span></span>
      <input type="range" className="w-full" value={value} min={min} max={max} step={step} onChange={(e) => onChange(+e.target.value)} />
    </label>
  );
}
export function Tabs<T extends string>({ value, onChange, options, label }: { value: T; onChange: (v: T) => void; options: readonly (readonly [T, string])[]; label: string }) {
  return (
    <div role="group" aria-label={label} className="inline-flex max-w-full flex-wrap gap-1 rounded-lg bg-raised p-1">
      {options.map(([v, t]) => (
        <button key={v} aria-pressed={v === value} onClick={() => onChange(v)}
          className={`min-h-8 rounded-md px-3 text-sm font-medium ${v === value ? 'bg-panel text-ink shadow-sm' : 'text-muted hover:text-ink'}`}>{t}</button>
      ))}
    </div>
  );
}
export function Facts({ items }: { items: (readonly [string, ReactNode])[] }) {
  return (
    <dl className="grid grid-cols-[repeat(auto-fit,minmax(10rem,1fr))] gap-x-6 gap-y-3 text-sm">
      {items.map(([k, v]) => <div key={k}><dt className="text-xs text-muted">{k}</dt><dd className="mt-0.5 font-medium break-words">{v}</dd></div>)}
    </dl>
  );
}

export class Boundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  render() {
    return this.state.failed
      ? <Failure message="This view stopped working. Reload the page to continue." retry={() => location.reload()} /> : this.props.children;
  }
}
