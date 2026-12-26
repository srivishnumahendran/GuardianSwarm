import { Table2, ZoomOut } from 'lucide-react';
import { useEffect, useId, useMemo, useRef, useState, type ReactNode } from 'react';
import { compact } from '../lib/format';

export interface Series { name: string; color: string; x: number[]; y: (number | null)[]; dashed?: boolean }
export interface Band { from: number; to: number; label: string }
interface Props {
  title: ReactNode; series: Series[]; xLabel: string; height?: number; bands?: Band[]; domain?: [number, number];
  format?: (v: number) => string; xFormat?: (v: number) => string;
  /** A synchronised position, e.g. replay time; onSeek makes the chart a scrubber instead of a zoom area. */
  cursor?: number; onSeek?: (x: number) => void; marks?: { x: number; label: string }[]; table?: boolean;
}

export function ticks(lo: number, hi: number, count = 4) {
  const span = hi - lo || 1, raw = span / count, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= count + 0.5)!;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-6; v += step) out.push(+v.toPrecision(10));
  return out;
}
export function nearestIndex(x: number[], v: number) {
  let lo = 0, hi = x.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (x[m] < v) lo = m; else hi = m; }
  return hi > 0 && Math.abs(x[hi] - v) < Math.abs(x[lo] - v) ? hi : Math.max(lo, 0);
}

export function LineChart({ title, series, xLabel, height = 220, bands = [], domain, format = compact, xFormat = compact, cursor, onSeek, marks = [], table = true }: Props) {
  const box = useRef<HTMLDivElement>(null), clip = useId();
  const [width, setWidth] = useState(600);
  const [zoom, setZoom] = useState<[number, number] | null>(null);
  const [hover, setHover] = useState<number | null>(null);
  const [drag, setDrag] = useState<number | null>(null);
  const [asTable, setTable] = useState(false);
  useEffect(() => {
    const o = new ResizeObserver(([e]) => setWidth(Math.max(240, e.contentRect.width)));
    o.observe(box.current!);
    return () => o.disconnect();
  }, []);

  const full = useMemo((): [number, number] => {
    const xs = series.flatMap((s) => (s.x.length ? [s.x[0], s.x[s.x.length - 1]] : []));
    return xs.length ? [Math.min(...xs), Math.max(...xs)] : [0, 1];
  }, [series]);
  const [x0, x1] = zoom ?? full;
  const [y0, y1] = useMemo(() => {
    if (domain) return domain;
    let lo = Infinity, hi = -Infinity;
    for (const s of series) s.y.forEach((v, i) => { if (v != null && s.x[i] >= x0 && s.x[i] <= x1) { lo = Math.min(lo, v); hi = Math.max(hi, v); } });
    if (lo > hi) return [0, 1];
    const pad = (hi - lo || Math.abs(hi) || 1) * 0.06;
    return [lo >= 0 && lo - pad < 0 ? 0 : lo - pad, hi + pad];
  }, [series, x0, x1, domain]);

  const L = 46, R = 12, T = bands.length ? 22 : 10, B = 24, W = width - L - R, H = height - T - B;
  const sx = (v: number) => L + ((v - x0) / (x1 - x0 || 1)) * W, sy = (v: number) => T + H - ((v - y0) / (y1 - y0 || 1)) * H;
  const paths = useMemo(() => series.map((s) => {
    let d = '', pen = false;
    s.y.forEach((v, i) => { if (v == null) { pen = false; return; } d += `${pen ? 'L' : 'M'}${sx(s.x[i]).toFixed(1)} ${sy(v).toFixed(1)}`; pen = true; });
    return d;
  }), [series, width, height, x0, x1, y0, y1]);

  const at = (e: { clientX: number; currentTarget: Element }) => {
    const r = e.currentTarget.getBoundingClientRect();
    return Math.min(x1, Math.max(x0, x0 + (((e.clientX - r.left) / r.width) * width - L) / W * (x1 - x0)));
  };
  const focus = hover ?? cursor ?? null;
  const rows = focus == null ? [] : series.flatMap((s) => {
    if (!s.x.length || focus < s.x[0] - 1e-9 || focus > s.x[s.x.length - 1] + 1e-9) return [];
    const i = nearestIndex(s.x, focus);
    return [{ s, x: s.x[i], y: s.y[i] }];
  });
  const key = (e: React.KeyboardEvent) => {
    const dir = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (e.key === 'Escape') { setHover(null); setZoom(null); }
    if (!dir) return;
    e.preventDefault(); e.stopPropagation();
    const next = Math.min(x1, Math.max(x0, (focus ?? x0) + dir * (x1 - x0) / 50));
    if (onSeek) onSeek(next); else setHover(next);
  };
  const name = typeof title === 'string' ? title : 'Chart';
  return (
    <figure className="min-w-0">
      <figcaption className="mb-1 flex min-h-8 flex-wrap items-center gap-x-4 gap-y-1 text-sm">
        <span className="font-medium">{title}</span>
        {series.length > 1 && series.map((s) => (
          <span key={s.name} className="inline-flex items-center gap-1.5 text-xs text-muted">
            <svg width="16" height="4" aria-hidden><line x1="0" x2="16" y1="2" y2="2" stroke={s.color} strokeWidth="2.5" strokeDasharray={s.dashed ? '4 3' : undefined} /></svg>{s.name}
          </span>
        ))}
        <span className="ml-auto flex gap-1">
          {zoom && <button className="btn min-h-7 px-2 text-xs" onClick={() => setZoom(null)}><ZoomOut size={13} aria-hidden /> Reset zoom</button>}
          {table && <button className="btn min-h-7 px-2 text-xs" aria-pressed={asTable} onClick={() => setTable(!asTable)} aria-label={`Show ${name} as a table`}><Table2 size={13} aria-hidden /></button>}
        </span>
      </figcaption>
      <div ref={box} className="relative">
        {asTable ? <DataTable series={series} xLabel={xLabel} format={format} xFormat={xFormat} height={height} /> : (
          <svg width="100%" height={height} viewBox={`0 0 ${width} ${height}`} role="img" tabIndex={0} onKeyDown={key}
            aria-label={`${name}. ${series.map((s) => s.name).join(', ')} against ${xLabel}. Use left and right arrows to read values.`}
            className={`block touch-pan-y select-none ${onSeek ? 'cursor-ew-resize' : 'cursor-crosshair'}`}
            onPointerDown={(e) => { if (onSeek) onSeek(at(e)); if (e.pointerType === 'mouse') { e.currentTarget.setPointerCapture(e.pointerId); setDrag(at(e)); } }}
            onPointerMove={(e) => { const v = at(e); setHover(v); if (onSeek && drag != null) onSeek(v); }}
            onPointerUp={(e) => { const v = at(e); if (!onSeek && drag != null && Math.abs(v - drag) > (x1 - x0) * 0.02) setZoom([Math.min(v, drag), Math.max(v, drag)]); setDrag(null); }}
            onPointerLeave={() => { setHover(null); }}>
            <defs><clipPath id={clip}><rect x={L} y={0} width={W} height={height} /></clipPath></defs>
            {bands.filter((b) => b.to > x0 && b.from < x1).map((b, i) => {
              const a = Math.max(L, sx(b.from)), z = Math.min(L + W, sx(b.to));
              return <g key={b.label}><rect x={a} width={z - a} y={T} height={H} fill="var(--ink)" opacity={i % 2 ? 0 : 0.035} />{z - a > 70 && <text x={a + 5} y={T - 7} fontSize="10.5" fill="var(--muted)">{b.label}</text>}</g>;
            })}
            {ticks(y0, y1).map((v) => <g key={v}><line x1={L} x2={L + W} y1={sy(v)} y2={sy(v)} stroke="var(--grid)" /><text x={L - 7} y={sy(v) + 3.5} textAnchor="end" fontSize="11" fill="var(--muted)" style={{ fontVariantNumeric: 'tabular-nums' }}>{format(v)}</text></g>)}
            {ticks(x0, x1, width > 460 ? 6 : 3).map((v) => <text key={v} x={sx(v)} y={height - 7} textAnchor={sx(v) > L + W - 14 ? 'end' : 'middle'} fontSize="11" fill="var(--muted)">{xFormat(v)}</text>)}
            <line x1={L} x2={L + W} y1={T + H} y2={T + H} stroke="var(--line)" />
            <g clipPath={`url(#${clip})`}>
              {marks.map((m, i) => <line key={i} x1={sx(m.x)} x2={sx(m.x)} y1={T} y2={T + H} stroke="var(--muted)" strokeDasharray="2 3"><title>{m.label}</title></line>)}
              {paths.map((d, i) => <path key={i} d={d} fill="none" stroke={series[i].color} strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" strokeDasharray={series[i].dashed ? '6 4' : undefined} />)}
              {drag != null && hover != null && !onSeek && <rect x={Math.min(sx(drag), sx(hover))} width={Math.abs(sx(hover) - sx(drag))} y={T} height={H} fill="var(--accent)" opacity="0.15" />}
              {cursor != null && <line x1={sx(cursor)} x2={sx(cursor)} y1={T} y2={T + H} stroke="var(--ink)" strokeWidth="1.5" />}
              {hover != null && <line x1={sx(hover)} x2={sx(hover)} y1={T} y2={T + H} stroke="var(--muted)" />}
              {rows.map(({ s, x, y }) => y != null && <circle key={s.name} cx={sx(x)} cy={sy(y)} r="4" fill={s.color} stroke="var(--panel)" strokeWidth="2" />)}
            </g>
          </svg>
        )}
        {hover != null && !asTable && rows.length > 0 && (
          <div className="pointer-events-none absolute top-1 z-20 max-w-64 rounded-md border border-line bg-panel px-2.5 py-1.5 text-xs shadow-lg"
            style={sx(hover) > width / 2 ? { right: width - sx(hover) + 12 } : { left: sx(hover) + 12 }}>
            <div className="text-muted">{xLabel} {xFormat(rows[0].x)}</div>
            {rows.map(({ s, y }) => <div key={s.name} className="mt-0.5 flex items-center gap-1.5"><span className="h-0.5 w-3 shrink-0" style={{ background: s.color }} /><b className="font-mono font-medium">{y == null ? 'n/a' : format(y)}</b><span className="text-muted">{s.name}</span></div>)}
          </div>
        )}
      </div>
      <div className="mt-0.5 text-right text-xs text-muted">{xLabel}</div>
    </figure>
  );
}

function DataTable({ series, xLabel, format, xFormat, height }: { series: Series[]; xLabel: string; format: (v: number) => string; xFormat: (v: number) => string; height: number }) {
  const longest = series.reduce((a, b) => (b.x.length > a.x.length ? b : a), series[0]);
  const step = Math.max(1, Math.ceil((longest?.x.length ?? 0) / 100));
  return (
    <div className="overflow-auto" style={{ height }} tabIndex={0} role="region" aria-label="Chart data">
      <table className="data"><thead><tr><th>{xLabel}</th>{series.map((s) => <th key={s.name}>{s.name}</th>)}</tr></thead>
        <tbody>{longest?.x.filter((_, i) => i % step === 0).map((x) => <tr key={x}><td>{xFormat(x)}</td>{series.map((s) => { const y = s.x.length ? s.y[nearestIndex(s.x, x)] : null; return <td key={s.name}>{y == null ? 'n/a' : format(y)}</td>; })}</tr>)}</tbody></table>
    </div>
  );
}

/** Centred moving average that ignores gaps. */
export function smooth(y: (number | null)[], window: number) {
  if (window <= 1) return y;
  const half = Math.floor(window / 2);
  return y.map((_, i) => {
    const part = y.slice(Math.max(0, i - half), i + half + 1).filter((v): v is number => v != null);
    return part.length ? part.reduce((a, b) => a + b, 0) / part.length : null;
  });
}
