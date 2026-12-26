import { Copy, X } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router';
import { NetworkDiagram } from '../components/NetworkDiagram';
import { Empty, Facts, Load, PageHead, Select } from '../components/ui';
import { useApi } from '../lib/api';
import { ALGO_COLOR, ALGORITHMS, bytes, int, num, policyName, scenarioName } from '../lib/format';
import type { Evaluation, Model } from '../lib/types';

export default function Models() {
  const models = useApi<Model[]>('models');
  return (
    <>
      <PageHead title="Model registry">All 20 packaged checkpoints. Nine are supported and load in the current evaluator; eleven are archived for provenance. Weights are not offered for download.</PageHead>
      <Load from={models} height={560}>{(m) => <Registry models={m} />}</Load>
    </>
  );
}
const name = (m: Model) => (m.status === 'supported' ? policyName(m.id) : m.title);

function Registry({ models }: { models: Model[] }) {
  const [params, setParams] = useSearchParams();
  const [query, setQuery] = useState(''), [algorithm, setAlgorithm] = useState(''), [status, setStatus] = useState('supported');
  const open = models.find((m) => m.id === params.get('id'));
  const rows = useMemo(() => models.filter((m) => (!algorithm || m.algorithm === algorithm) && (!status || m.status === status)
    && `${m.id} ${name(m)} ${m.recipe} ${m.notes} ${m.sha256}`.toLowerCase().includes(query.toLowerCase().trim())), [models, query, algorithm, status]);
  const show = (id: string | null) => setParams((p) => { id ? p.set('id', id) : p.delete('id'); return p; }, { replace: true });
  return (
    <>
      <div className="mb-4 grid gap-3 sm:grid-cols-[1fr_11rem_11rem]">
        <label className="block text-xs font-medium text-muted"><span className="mb-1 block">Search</span><input type="search" className="field text-ink" placeholder="Name, recipe or hash" value={query} onChange={(e) => setQuery(e.target.value)} /></label>
        <Select label="Algorithm" value={algorithm} onChange={setAlgorithm} options={[['', 'All'], ...Object.entries(ALGORITHMS)]} />
        <Select label="Status" value={status} onChange={setStatus} options={[['', 'All'], ['supported', 'Supported'], ['archived', 'Archived']]} />
      </div>
      {rows.length ? <div className="panel overflow-x-auto" tabIndex={0} role="region" aria-label="Checkpoints"><table className="data">
        <thead><tr>{['Model', 'Status', 'Steps', 'Selected by', 'Run’s best validation', 'Parameters', 'Size', 'SHA-256'].map((h) => <th key={h}>{h}</th>)}</tr></thead>
        <tbody>{rows.map((m) => (
          <tr key={m.id} className="hover:bg-raised">
            <td><button className="inline-flex items-center gap-2 text-left font-medium underline-offset-2 hover:underline" onClick={() => show(m.id)}><span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: ALGO_COLOR[m.algorithm ?? ''] ?? 'var(--neutral)' }} />{name(m)}</button></td>
            <td>{m.status === 'supported' ? 'Supported' : 'Archived'}</td><td>{m.step == null ? 'n/a' : int(m.step)}</td><td className="whitespace-nowrap">{m.selection ? (m.selection.startsWith('Last') ? 'Last step' : 'Best validation') : 'n/a'}</td>
            <td>{num(m.best_validation, 3)}</td><td>{int(m.parameters)}</td><td className="whitespace-nowrap">{bytes(m.bytes)}</td><td className="font-mono text-[13px]">{m.sha256.slice(0, 10)}</td>
          </tr>))}</tbody>
      </table></div> : <Empty>No model matches these filters.</Empty>}
      <p className="prose-body mt-3 text-sm">The validation score is the best one in the training run, so a “best” and an “end of 250k” checkpoint from the same run show the same number.</p>
      {open && <Detail m={open} models={models} close={() => show(null)} />}
    </>
  );
}

function Detail({ m, models, close }: { m: Model; models: Model[]; close: () => void }) {
  const ref = useRef<HTMLDialogElement>(null), [copied, setCopied] = useState(false);
  const evaluation = useApi<Evaluation>(m.status === 'supported' ? 'evaluation' : null).data;
  useEffect(() => { const d = ref.current!; if (!d.open) d.showModal(); return () => d.close(); }, []);
  const cells = evaluation?.cells.filter((c) => c.policy === m.id) ?? [];
  return (
    <dialog ref={ref} onClose={close} onClick={(e) => e.target === ref.current && close()} aria-labelledby="model-title"
      className="mr-0 h-dvh max-h-none w-full max-w-xl overflow-y-auto border-l border-line bg-panel p-0 text-ink backdrop:bg-black/50">
      <div className="space-y-7 p-6">
        <div className="flex items-start justify-between gap-4"><div><h2 id="model-title">{name(m)}</h2><p className="mt-1 text-sm text-muted">{m.recipe || m.notes}</p></div><button className="btn px-2.5" onClick={close} aria-label="Close"><X size={16} aria-hidden /></button></div>
        <Facts items={[
          ['Status', m.status === 'supported' ? 'Supported by the current evaluator' : 'Archived'], ['Algorithm', m.algorithm ? ALGORITHMS[m.algorithm] : 'Actor weights only'],
          ['Training steps', m.step == null ? 'Not recorded' : int(m.step)], ['Training seed', m.seed ?? 'Not recorded'], ['Selected by', m.selection ?? 'Not recorded'],
          ['Observation → action', `${m.observation_dim} → ${m.action_dim}`], ['Parameters', int(m.parameters)], ['File size', bytes(m.bytes)],
          ...(m.run ? [['Training run', <Link key="r" className="underline" to={`/analytics?runs=${m.run}`}>{m.run}</Link>] as const] : []),
        ]} />
        <section><h3 className="mb-3">Architecture</h3><NetworkDiagram networks={m.networks} /></section>
        {cells.length > 0 && <section><h3 className="mb-2">Held-out results</h3><table className="data"><thead><tr><th>Scenario</th><th>Intercepted</th><th>Weighted protection</th></tr></thead><tbody>{cells.map((c) => <tr key={c.scenario}><td>{scenarioName(c.scenario)}</td><td>{num(c.metrics.interception_rate.mean)}</td><td>{num(c.metrics.weighted_protection_score.mean)}</td></tr>)}</tbody></table>
          <Link className="btn mt-3" to={`/replay?id=${m.id}__standard__10000`}>Watch a replay</Link></section>}
        <section className="text-sm"><h3 className="mb-2">Provenance</h3>
          <dl className="space-y-3">
            <div><dt className="text-xs text-muted">File</dt><dd className="font-mono text-[13px] break-all">{m.file}</dd></div>
            <div><dt className="text-xs text-muted">SHA-256 of the packaged file</dt><dd className="font-mono text-[13px] break-all">{m.sha256}</dd>
              <button className="btn mt-1.5 min-h-8 text-xs" onClick={() => navigator.clipboard?.writeText(m.sha256).then(() => setCopied(true), () => {})}><Copy size={13} aria-hidden /> {copied ? 'Copied' : 'Copy hash'}</button></div>
            {m.original_sha256 && <div><dt className="text-xs text-muted">SHA-256 of the training checkpoint it was cut from</dt><dd className="font-mono text-[13px] break-all">{m.original_sha256}</dd></div>}
            {m.observation_signature && <div><dt className="text-xs text-muted">Compatibility</dt><dd>Observation code and network source match the ones used in training. Signature <span className="font-mono text-[13px]">{m.observation_signature.slice(0, 16)}</span></dd></div>}
            {m.identical_to.length > 0 && <div><dt className="text-xs text-muted">Byte-identical copy of</dt><dd>{m.identical_to.map((i) => models.find((x) => x.id === i)?.file).join(', ')}</dd></div>}
          </dl>
        </section>
      </div>
    </dialog>
  );
}
