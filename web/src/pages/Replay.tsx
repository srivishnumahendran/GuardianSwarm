import { Bookmark, Camera, Download, Expand, Layers as LayersIcon, Link2, Pause, Play, RotateCcw, SkipBack, SkipForward, X } from 'lucide-react';
import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useSearchParams } from 'react-router';
import { LineChart, type Series } from '../components/LineChart';
import { OutcomeBar } from '../components/OutcomeBar';
import { LAYERS, type Layers, type View } from '../components/layers';
import { Failure, Facts, Help, Load, Loading, PageHead, Section, Select, SourceTag, Tabs } from '../components/ui';
import { apiUrl, download, useApi } from '../lib/api';
import { useClock } from '../lib/clock';
import { byPolicy, METRIC_HELP, num, pct, policyName, SCENARIOS, scenarioName, shortPolicy } from '../lib/format';
import { AGENTS, agentCode, agentColor, aliveAt, endOf, isDefender, locate, markers, position, speed, telemetryCsv, times } from '../lib/replay';
import type { Environment, Replay, ReplayInfo } from '../lib/types';

const Scene = lazy(() => import('../components/Scene'));
const LAYER_NAMES: Record<keyof Layers, string> = { trails: 'Trails (12 s)', labels: 'Labels', sensors: 'Sensor range', roads: 'Roads', events: 'Event markers' };
import { DEFAULT_REPLAY } from './defaults';

export default function ReplayPage() {
  const list = useApi<ReplayInfo[]>('replays'), env = useApi<Environment>('environment');
  return (
    <>
      <PageHead title="Replay">Full episodes from the project’s quadrotor simulator, rendered in your browser. Every replay uses the first held-out seeds, fixed in advance, so weak episodes are shown as they are.</PageHead>
      <Load from={list} height={560}>{(l) => <Load from={env} height={560}>{(e) => <Studio list={l} env={e} />}</Load>}</Load>
    </>
  );
}

function Studio({ list, env }: { list: ReplayInfo[]; env: Environment }) {
  const [params, setParams] = useSearchParams();
  const wanted = params.get('id');
  const id = wanted ?? DEFAULT_REPLAY, vs = params.get('vs');
  const info = list.find((r) => r.id === id), other = list.find((r) => r.id === vs);
  const main = useApi<Replay>(info ? `replays/${id}` : null), second = useApi<Replay>(other ? `replays/${vs}` : null);
  const a = main.data, b = other ? second.data : undefined;
  const end = Math.max(a ? endOf(a) : 0, b ? endOf(b) : 0);
  const clock = useClock(end, Math.max(0, Number(params.get('t')) || 0));
  const [layers, setLayers] = useState(LAYERS), [view, setView] = useState<View>('perspective'), [selected, select] = useState<number | null>(null);
  const [notice, setNotice] = useState('');
  const stage = useRef<HTMLDivElement>(null), canvas = useRef<HTMLCanvasElement>(null), canvasB = useRef<HTMLCanvasElement>(null);
  const names = useMemo(() => env.assets.map((x) => x.name), [env]);

  const go = (next: Record<string, string | null>) => {
    clock.seek(0);
    setParams((p) => { for (const [k, v] of Object.entries(next)) v ? p.set(k, v) : p.delete(k); p.delete('t'); return p; }, { replace: true });
  };
  const pick = (policy: string, scenario: string, seed: number, key = 'id') => {
    const same = list.filter((r) => r.policy === policy && r.scenario === scenario);
    const hit = same.find((r) => r.seed === seed) ?? same[0];
    if (!hit) return;
    // The comparison always follows the scenario and seed of the main replay.
    const partner = key === 'id' && other ? list.find((r) => r.policy === other.policy && r.scenario === hit.scenario && r.seed === hit.seed)?.id ?? null : undefined;
    go(partner === undefined ? { [key]: hit.id } : { [key]: hit.id, vs: partner });
  };
  const say = (text: string) => { setNotice(text); setTimeout(() => setNotice(''), 3500); };

  const { toggle, seek, ref } = clock;
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest('input, select, textarea, button, a, summary, [role=img][tabindex]') || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === ' ') { e.preventDefault(); toggle(); }
      if (e.key === 'ArrowLeft') seek(ref.current - 0.5);
      if (e.key === 'ArrowRight') seek(ref.current + 0.5);
    };
    addEventListener('keydown', onKey);
    return () => removeEventListener('keydown', onKey);
  }, [toggle, seek, ref]);

  if (!info) return <Failure message={`There is no replay called “${id.slice(0, 80)}”.`} retry={() => go({ id: null, vs: null })} />;
  const policies = [...new Set(list.map((r) => r.policy))].sort(byPolicy);
  const seeds = list.filter((r) => r.policy === info.policy && r.scenario === info.scenario).map((r) => r.seed);
  const events = a ? markers(a, names) : [];

  const screenshot = () => {
    const shots = [canvas.current, b ? canvasB.current : null].filter((c): c is HTMLCanvasElement => !!c);
    if (!shots.length) return say('Screenshots need WebGL.');
    const out = document.createElement('canvas');
    out.width = shots.reduce((w, c) => w + c.width, 0); out.height = shots[0].height + 60;
    const g = out.getContext('2d')!, css = getComputedStyle(document.documentElement);
    g.fillStyle = css.getPropertyValue('--panel'); g.fillRect(0, 0, out.width, out.height);
    shots.reduce((x, c) => { g.drawImage(c, x, 0); return x + c.width; }, 0);
    g.fillStyle = css.getPropertyValue('--ink'); g.font = '24px "IBM Plex Sans Variable", sans-serif';
    g.fillText(`GuardianSwarm · ${policyName(info.policy)}${b ? ` vs ${policyName(b.policy)}` : ''} · ${scenarioName(info.scenario)} · seed ${info.seed} · ${clock.t.toFixed(1)} s`, 20, out.height - 22, out.width - 40);
    out.toBlob((blob) => blob && download(`${info.id}_${clock.t.toFixed(1)}s.png`, blob, 'image/png'));
  };
  const share = async () => {
    const url = new URL(location.href);
    url.searchParams.set('id', id); url.searchParams.set('t', clock.t.toFixed(1));
    try { await navigator.clipboard.writeText(url.href); say('Link to this moment copied.'); } catch { say(url.href); }
  };

  return (
    <>
      <div className="mb-3 grid grid-cols-2 gap-3 lg:grid-cols-[1.4fr_1fr_0.6fr_1.4fr]">
        <Select label="Policy" value={info.policy} onChange={(v) => pick(v, info.scenario, info.seed)} options={policies.map((p) => [p, policyName(p)])} />
        <Select label="Scenario" value={info.scenario} onChange={(v) => pick(info.policy, v, info.seed)} options={Object.keys(SCENARIOS).filter((s) => list.some((r) => r.scenario === s)).map((s) => [s, scenarioName(s)])} />
        <Select label="Episode seed" value={String(info.seed)} onChange={(v) => pick(info.policy, info.scenario, +v)} options={seeds.map((s) => [String(s), String(s)])} />
        <Select label="Compare with" value={other?.policy ?? ''} onChange={(v) => (v ? pick(v, info.scenario, info.seed, 'vs') : go({ vs: null }))} options={[['', 'Nothing'], ...policies.filter((p) => p !== info.policy).map((p) => [p, policyName(p)] as const)]} />
      </div>
      <p className="mb-3 flex flex-wrap items-center gap-x-4 gap-y-1 text-sm text-muted"><SourceTag kind="simulated" /> {SCENARIOS[info.scenario]?.[1]}{other && ' Both policies face the same seed: identical weather, starting points and destinations.'}</p>

      <div ref={stage} className="panel overflow-hidden [&:fullscreen]:flex [&:fullscreen]:flex-col">
        <div className={`grid min-h-0 flex-1 ${other ? 'md:grid-cols-2' : ''}`}>
          {([[main, info, canvas], ...(other ? [[second, other, canvasB]] : [])] as [typeof main, ReplayInfo, typeof canvas][]).map(([r, i, c], k) => (
            <div key={k} className={`relative min-w-0 ${other ? 'h-[38dvh] md:h-[56dvh]' : 'h-[52dvh] md:h-[62dvh]'} min-h-64 ${k ? 'border-t border-line md:border-t-0 md:border-l' : ''} [:fullscreen_&]:h-auto`}>
              {r.error ? <div className="p-4"><Failure message={r.error} retry={r.retry} /></div> : !r.data ? <Loading height={300} label="Loading replay" /> : (
                <Suspense fallback={<Loading height={300} label="Preparing the 3D view" />}>
                  <Scene className={`absolute inset-0 transition-opacity ${r.stale ? 'opacity-50' : ''}`} replay={r.data} env={env} time={clock.ref} t={clock.t} markers={markers(r.data, names)} layers={layers} view={view} selected={selected} onSelect={select} canvas={c} />
                </Suspense>
              )}
              <div className="pointer-events-none absolute top-3 left-3 rounded-md bg-panel/90 px-2.5 py-1.5 text-xs"><b className="font-medium">{policyName(i.policy)}</b><div className="text-muted">{i.weather} weather · seed {i.seed}</div></div>
            </div>
          ))}
        </div>
        <div className="border-t border-line p-3">
          <div className="relative mb-2 pt-3">
            {/* A pointer shortcut only: the Events list and the next/previous buttons do the same for everyone. */}
            {events.map((m, i) => (
              <span key={i} aria-hidden data-event className="absolute top-0 h-4 w-4 -translate-x-1/2 cursor-pointer" style={{ left: `calc(8px + (100% - 16px) * ${end ? m.t / end : 0})` }} title={`${m.t.toFixed(1)} s · ${m.label}`} onClick={() => seek(m.t)}>
                <span className={`mx-auto block h-2.5 w-2.5 ${m.kind === 'interception' ? 'rounded-full bg-[var(--s1)]' : 'rotate-45 bg-[var(--bad)]'}`} />
              </span>
            ))}
            <input type="range" className="block w-full" min={0} max={end || 1} step={0.05} value={clock.t} onChange={(e) => { clock.pause(); seek(+e.target.value); }} aria-label="Timeline" aria-valuetext={`${clock.t.toFixed(1)} of ${end.toFixed(1)} seconds`} />
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button className="btn btn-primary w-24" onClick={toggle} disabled={!a}>{clock.playing ? <><Pause size={15} aria-hidden /> Pause</> : <><Play size={15} aria-hidden /> Play</>}</button>
            <button className="btn px-2.5" onClick={() => seek(0)} aria-label="Restart"><RotateCcw size={15} aria-hidden /></button>
            <button className="btn px-2.5" onClick={() => seek([...events].reverse().find((m) => m.t < clock.t - 0.3)?.t ?? 0)} aria-label="Previous event"><SkipBack size={15} aria-hidden /></button>
            <button className="btn px-2.5" onClick={() => seek(events.find((m) => m.t > clock.t + 0.05)?.t ?? end)} aria-label="Next event"><SkipForward size={15} aria-hidden /></button>
            <span className="px-1 font-mono text-sm tabular-nums" data-testid="time">{clock.t.toFixed(1)} / {end.toFixed(1)} s</span>
            <select className="field w-auto" aria-label="Playback speed" value={clock.speed} onChange={(e) => clock.setSpeed(+e.target.value)}>{[0.5, 1, 2, 4, 8].map((s) => <option key={s} value={s}>{s}×</option>)}</select>
            <Tabs label="Camera" value={view} onChange={setView} options={[['perspective', '3D'], ['top', 'Top'], ['follow', 'Follow']]} />
            <details className="relative">
              <summary className="btn list-none"><LayersIcon size={15} aria-hidden /> Layers</summary>
              <div className="panel absolute bottom-full left-0 z-20 mb-1 w-48 p-2 shadow-lg">
                {(Object.keys(LAYER_NAMES) as (keyof Layers)[]).map((k) => <label key={k} className="flex min-h-8 items-center gap-2 text-sm"><input type="checkbox" checked={layers[k]} onChange={() => setLayers({ ...layers, [k]: !layers[k] })} />{LAYER_NAMES[k]}</label>)}
              </div>
            </details>
            <span className="ml-auto flex gap-2">
              <button className="btn px-2.5" onClick={share} aria-label="Copy a link to this moment" title="Copy a link to this moment"><Link2 size={15} aria-hidden /></button>
              <button className="btn px-2.5" onClick={screenshot} aria-label="Save a screenshot" title="Save a screenshot"><Camera size={15} aria-hidden /></button>
              <button className="btn px-2.5" onClick={() => (document.fullscreenElement ? document.exitFullscreen() : stage.current?.requestFullscreen?.())} aria-label="Full screen" title="Full screen"><Expand size={15} aria-hidden /></button>
            </span>
          </div>
          <p role="status" className="mt-1 min-h-5 text-xs break-all text-muted">{notice || 'Drag to orbit, scroll to zoom, right-drag to pan. Space plays, arrow keys step. Drones are drawn enlarged.'}</p>
        </div>
      </div>

      {a && <div className={main.stale ? 'opacity-60' : ''}><Inspect a={a} b={b} info={info} other={other} env={env} clock={clock} selected={selected} select={select} events={events} /></div>}
    </>
  );
}

function Inspect({ a, b, info, other, env, clock, selected, select, events }: {
  a: Replay; b?: Replay; info: ReplayInfo; other?: ReplayInfo; env: Environment; clock: ReturnType<typeof useClock>; selected: number | null; select: (i: number | null) => void; events: ReturnType<typeof markers>;
}) {
  const [metric, setMetric] = useState<'nearest' | 'altitude' | 'speed' | 'return'>('nearest');
  const [frame] = locate(a, clock.t);
  const chart = useCallback((r: Replay): Series[] => {
    const x = times(r), agents = metric === 'altitude' || metric === 'speed' ? [0, 1, 2, 3, 4, 5] : [3, 4, 5];
    const shown = selected != null && agents.includes(selected) ? [selected] : agents;
    const tone = ['var(--s1)', 'var(--s3)', 'var(--s4)'];
    return shown.map((i) => ({
      name: agentCode(i), x, dashed: agents.length > 3 && !isDefender(i), color: tone[i % 3],
      y: r.track.step.map((_, f) => !aliveAt(r, f, i) && metric !== 'return' ? null : metric === 'nearest' ? r.track.nearest[f][i - 3] : metric === 'altitude' ? r.track.pos[f][i * 3 + 2] / 100 : metric === 'speed' ? speed(r, i, f) : r.track.ret[f][i - 3]),
    }));
  }, [metric, selected]);
  const seriesA = useMemo(() => chart(a), [chart, a]), seriesB = useMemo(() => (b ? chart(b) : []), [chart, b]);
  const title = { nearest: 'Distance to nearest active intruder (m)', altitude: 'Altitude (m)', speed: 'Speed (m/s)', return: 'Cumulative reward' }[metric];
  return (
    <>
      <Section title="Telemetry" source="simulated" note="Charts and the 3D view share one clock. Click or drag on a chart to move both." actions={
        <Tabs label="Telemetry channel" value={metric} onChange={setMetric} options={[['nearest', 'Distance'], ['altitude', 'Altitude'], ['speed', 'Speed'], ['return', 'Reward']]} />}>
        <div className={`grid gap-4 ${b ? 'lg:grid-cols-2' : ''}`}>
          <div className="panel p-4"><LineChart title={b ? `${shortPolicy(a.policy)}: ${title.toLowerCase()}` : title} series={seriesA} xLabel="Simulated time (s)" cursor={clock.t} onSeek={clock.seek} marks={events.map((e) => ({ x: e.t, label: e.label }))} /></div>
          {b && <div className="panel p-4"><LineChart title={`${shortPolicy(b.policy)}: ${title.toLowerCase()}`} series={seriesB} xLabel="Simulated time (s)" cursor={Math.min(clock.t, endOf(b))} onSeek={clock.seek} /></div>}
        </div>
      </Section>
      <div className="grid gap-x-8 grid-cols-[minmax(0,1fr)] lg:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)]">
        <Section title="Agents now" note="Select an agent to follow it and isolate its charts.">
          <div className="panel overflow-x-auto" tabIndex={0} role="region" aria-label="Agents now">
            <table className="data" data-testid="agents">
              <thead><tr><th>Agent</th><th>State</th><th>Position (m)</th><th>Altitude</th><th>Speed</th></tr></thead>
              <tbody>{[3, 4, 5, 0, 1, 2].map((i) => {
                // Events fall between recorded frames, so an agent that just ended may still be alive in the latest one.
                const ended = events.find((e) => e.agent === i && e.t <= clock.t + 1e-6 && e.kind !== 'target_switch');
                const active = !ended && aliveAt(a, frame, i), [x, y, z] = position(a, i, frame);
                return (
                  <tr key={i} className={selected === i ? 'bg-raised' : ''}>
                    <td><button className="inline-flex min-h-6 items-center gap-2 font-medium" aria-pressed={selected === i} onClick={() => select(selected === i ? null : i)}><span className={`h-2.5 w-2.5 ${isDefender(i) ? 'rounded-full' : 'rotate-45'}`} style={{ background: agentColor(i) }} />{AGENTS[i]}</button></td>
                    <td>{active ? 'Active' : ended ? ended.label.split(',')[0].split(':')[0] : 'Inactive'}</td>
                    <td className="font-mono whitespace-nowrap">{active ? `${x.toFixed(1)}, ${y.toFixed(1)}` : 'n/a'}</td>
                    <td className="font-mono">{active ? `${z.toFixed(1)} m` : 'n/a'}</td><td className="font-mono">{active ? `${speed(a, i, frame).toFixed(1)} m/s` : 'n/a'}</td>
                  </tr>);
              })}</tbody>
            </table>
          </div>
        </Section>
        <Section title="Events">
          {events.length ? <ol data-testid="events" className="panel divide-y divide-line/60">{events.map((e, i) => <li key={i}><button className={`flex w-full gap-3 px-3 py-2 text-left text-sm hover:bg-raised ${e.t > clock.t ? 'text-muted' : ''}`} onClick={() => clock.seek(e.t)}><span className="w-14 shrink-0 font-mono">{e.t.toFixed(1)} s</span>{e.label}</button></li>)}</ol> : <p className="panel p-4 text-sm text-muted">No events: every intruder was still active at the time limit.</p>}
          <Bookmarks id={info.id} clock={clock} />
        </Section>
      </div>
      <Section title="Episode summary" note="One episode shows behaviour, not performance. The Evaluation page has the averages.">
        <div className="grid gap-4 lg:grid-cols-2">{[[a, info], ...(b && other ? [[b, other]] : [])].map(([r, i]) => <Summary key={(i as ReplayInfo).id} r={r as Replay} info={i as ReplayInfo} env={env} />)}</div>
      </Section>
    </>
  );
}

function Summary({ r, info, env }: { r: Replay; info: ReplayInfo; env: Environment }) {
  const m = r.metrics as Record<string, number | null>;
  return (
    <div className="panel p-4">
      <h3 className="mb-3">{policyName(info.policy)}</h3>
      <OutcomeBar values={[info.interception_rate, info.breach_rate, info.unresolved_rate, info.intruder_failure_rate]} legend />
      <div className="mt-4"><Facts items={[
        ['Weighted protection', <span key="w" className="inline-flex items-center gap-1">{num(m.weighted_protection_score)}<Help label="weighted protection" text={METRIC_HELP.weighted_protection_score} /></span>],
        ['Duration', `${info.seconds.toFixed(1)} s`], ['Defender failures', String(m.defender_failures)],
        ['Safety filter changes', <span key="s" className="inline-flex items-center gap-1">{m.safety_interventions}<Help label="safety filter changes" text={METRIC_HELP.safety_interventions} /></span>],
        ['Sites not breached', pct(m.asset_protection_rate)], ['Sensor range', `${r.sensor_range} m`],
        ['Capture radius', `${env.capture_radius} m`], ['Recording rate', `${1 / (r.stride * r.dt)} Hz`],
      ]} /></div>
      <p className="mt-4 text-xs break-all text-muted">{r.checkpoint_sha256 ? <>Weights SHA-256 <span className="font-mono">{r.checkpoint_sha256}</span></> : 'Scripted baseline: no learned weights.'}</p>
      <div className="mt-3 flex flex-wrap gap-2">
        <a className="btn" href={apiUrl(`replays/${r.id}`)} download={`${r.id}.json`}><Download size={14} aria-hidden /> Replay JSON</a>
        <button className="btn" onClick={() => download(`${r.id}.csv`, telemetryCsv(r), 'text/csv')}><Download size={14} aria-hidden /> Telemetry CSV</button>
      </div>
    </div>
  );
}

function Bookmarks({ id, clock }: { id: string; clock: ReturnType<typeof useClock> }) {
  const key = `gs-bookmarks-${id}`;
  const [list, set] = useState<number[]>([]);
  useEffect(() => { try { const v = JSON.parse(localStorage.getItem(key) ?? '[]'); set(Array.isArray(v) ? v.filter((x) => typeof x === 'number') : []); } catch { set([]); } }, [key]);
  const save = (v: number[]) => { set(v); try { localStorage.setItem(key, JSON.stringify(v)); } catch { /* private mode: keep for this visit */ } };
  return (
    <div className="mt-3 flex flex-wrap items-center gap-2 text-sm">
      <button className="btn" onClick={() => save([...new Set([...list, +clock.t.toFixed(1)])].sort((x, y) => x - y).slice(0, 20))}><Bookmark size={14} aria-hidden /> Bookmark {clock.t.toFixed(1)} s</button>
      {list.map((t) => <span key={t} className="inline-flex items-center rounded-md border border-line"><button className="px-2 py-1.5 font-mono" onClick={() => clock.seek(t)}>{t.toFixed(1)} s</button><button className="p-1.5 text-muted hover:text-ink" aria-label={`Remove bookmark at ${t} seconds`} onClick={() => save(list.filter((x) => x !== t))}><X size={13} aria-hidden /></button></span>)}
    </div>
  );
}
