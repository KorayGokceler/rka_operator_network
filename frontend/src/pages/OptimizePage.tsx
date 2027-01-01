/**
 * Automatic design search. Left: what may change, what is wanted, what must hold. Stage: the search as it runs, the best
 * designs against the start design, and their check with the full-wave solver.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import type { Data, Layout } from 'plotly.js';
import { useQueryClient } from '@tanstack/react-query';
import { useLocation, useParams } from 'react-router-dom';
import { useGo } from '../lib/useGo';
import { bt, DICTIONARIES, useLang, useT, type Lang } from '../i18n';
import { useDemoBaseMesh, useDemoFamilies, useDemoMorph, type DemoFamily, type DemoParamSpec } from '../api/demo';
import {
  deleteOptimization,
  startOptimization,
  stopOptimization,
  useOptimization,
  useOptimizations,
  verifyDesigns,
  type FoundDesign,
  type OptimizeRun,
  type Verification,
} from '../api/optimize';
import { PLOT_COLORS, PlotlyChart } from '../charts/PlotlyChart';
import { Section, StageTitle, Workspace } from '../components/Shell';
import { ReportMenu } from '../components/ReportMenu';
import { ModelNote } from '../components/ModelNote';
import { Check, Empty, Field, Loading, NumInput, ProgressBar, Spinner, Toggle } from '../components/ui';
import { formatNumber, downloadBlob, formatDateTime, formatDuration, formatFrequency, formatInt } from '../lib/format';
import { designsCsv, evaluations, formProblem, initialForm, inputScale, meanCurve, showParam, toRequest, type OptimizeForm } from '../lib/optimize';
import { useUi } from '../store/ui';
import { computeBounds } from '../three/meshUtils';
import { DemoScene } from './demo/DemoScene';
import { errorText } from './demo/common';
import { useShape } from './demo/useUav';
import './optimize.css';

const db = (x: number | null | undefined, digits = 1) => (x == null || !Number.isFinite(x) ? '–' : x.toFixed(digits).replace('-', '−'));
const signed = (x: number, digits = 1) => `${x > 0 ? '+' : x < 0 ? '−' : ''}${Math.abs(x).toFixed(digits)}`;
const client = `o${Math.random().toString(36).slice(2, 12)}`;

/** What another page hands over: the design it shows. */
export interface OptimizeStart {
  family: string;
  model: string | null;
  params: Record<string, number>;
}

const paramLabels = (lang: Lang): Record<string, string> => ({ ...DICTIONARIES[lang].demo.paramLabels, ...DICTIONARIES[lang].demo.uav.labels });

/** With the part of the aircraft in front: several parts have a "height", and a report shows them in one list. */
function groupedLabels(lang: Lang, fam: DemoFamily | null): Record<string, string> {
  const labels = paramLabels(lang);
  const groups = DICTIONARIES[lang].demo.uav.groups;
  for (const p of fam?.params ?? []) {
    const group = p.group && groups[p.group];
    if (group && labels[p.name]) labels[p.name] = `${group}: ${labels[p.name]}`;
  }
  return labels;
}

function useLabels() {
  const lang = useLang((s) => s.lang);
  return useMemo(() => paramLabels(lang), [lang]);
}

export default function OptimizePage() {
  const T = useT().optimize;
  const { id } = useParams();
  const handed = (useLocation().state ?? null) as OptimizeStart | null;
  const families = useDemoFamilies();
  const list = families.data?.families ?? [];
  if (families.isLoading) return <Loading text={T.loading} />;
  if (families.isError || !list.length)
    return (
      <div className="page">
        <div className="page-title">
          <h1>{T.title}</h1>
        </div>
        {families.isError ? <div className="alert err">{errorText(families.error)}</div> : <Empty>{T.noFamily}</Empty>}
      </div>
    );
  return <Studio key={handed ? `${handed.family}` : 'own'} families={list} id={id ?? null} handed={handed} />;
}

function Studio({ families, id, handed }: { families: DemoFamily[]; id: string | null; handed: OptimizeStart | null }) {
  const i18n = useT();
  const T = i18n.optimize;
  const navigate = useGo();
  const qc = useQueryClient();
  const labels = useLabels();
  const runs = useOptimizations();
  const run = useOptimization(id);
  const first = families.find((f) => f.id === handed?.family) ?? families.find((f) => f.models.length) ?? families[0];
  const [famId, setFamId] = useState(first.id);
  const fam = families.find((f) => f.id === famId) ?? first;
  const [modelSel, setModelSel] = useState<string | null>(handed?.model ?? null);
  const model = fam.models.find((m) => m.path === modelSel) ?? fam.models[0] ?? null;
  const [form, setForm] = useState<OptimizeForm>(() => initialForm(fam, handed?.family === fam.id ? handed.params : undefined));
  const [section, setSection] = useState<string | null>('goal');
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const patch = (p: Partial<OptimizeForm>) => setForm((f) => ({ ...f, ...p }));
  const pickFamily = (fid: string) => {
    const f = families.find((x) => x.id === fid);
    if (!f) return;
    setFamId(fid);
    setModelSel(null);
    setForm(initialForm(f));
  };
  // the open run is polled faster than the list: once it has ended it no longer counts as running
  const active = runs.data?.find((r) => r.state === 'running' && !(run.data?.id === r.id && run.data.state !== 'running')) ?? null;
  const runState = run.data?.state;
  useEffect(() => {
    if (runState && runState !== 'running') void qc.invalidateQueries({ queryKey: ['optimize', 'runs'] });
  }, [runState, qc]);
  const problem = !model ? 'model' : formProblem(form, fam);
  const nOn = fam.params.filter((p) => form.variables[p.name]?.on).length;

  const act = async (fn: () => Promise<unknown>) => {
    setBusy(true);
    setError(null);
    try {
      await fn();
      await qc.invalidateQueries({ queryKey: ['optimize'] });
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  };
  const start = () =>
    act(async () => {
      const r = await startOptimization(toRequest(form, fam, model!.path));
      navigate(`/optimizasyon/${r.id}`);
    });

  const groups = useMemo(() => {
    const m = new Map<string, DemoParamSpec[]>();
    for (const p of fam.params) m.set(p.group ?? '', [...(m.get(p.group ?? '') ?? []), p]);
    return [...m.entries()];
  }, [fam]);
  const setVar = (name: string, v: Partial<OptimizeForm['variables'][string]>) =>
    setForm((f) => ({ ...f, variables: { ...f.variables, [name]: { ...f.variables[name], ...v } } }));
  const setAll = (ps: DemoParamSpec[], on: boolean) =>
    setForm((f) => ({ ...f, variables: { ...f.variables, ...Object.fromEntries(ps.map((p) => [p.name, { ...f.variables[p.name], on }])) } }));

  const goalText = form.goal === 'target' ? `${T.goals.target} ${form.target} dBsm` : T.goals[form.goal];
  const drawer = (
    <>
      <Section id="design" title={T.design} value={bt(fam.name)} warn={!model}>
        <div className="fieldset">
          <Field label={T.family}>
            <select aria-label={T.family} data-testid="opt-family" value={fam.id} onChange={(e) => pickFamily(e.target.value)}>
              {families.map((f) => (
                <option key={f.id} value={f.id}>
                  {bt(f.name)}
                </option>
              ))}
            </select>
          </Field>
          {model ? (
            <Field label={T.model}>
              <select aria-label={T.model} data-testid="opt-model" value={model.path} onChange={(e) => setModelSel(e.target.value)}>
                {fam.models.map((m) => (
                  <option key={m.path} value={m.path}>
                    {m.name}
                  </option>
                ))}
              </select>
            </Field>
          ) : (
            <div className="alert warn">{T.noModel}</div>
          )}
          <div className="small muted">{T.startHint}</div>
          <button
            type="button"
            className="btn sm"
            style={{ alignSelf: 'flex-start' }}
            onClick={() => navigate('/tasarim', { state: { family: fam.id, model: model?.path ?? null, params: form.base } satisfies OptimizeStart })}
          >
            {T.editStart}
          </button>
        </div>
      </Section>
      <Section id="goal" title={T.goal} value={`${goalText} · ${T.statistics[form.statistic]}`} warn={problem === 'angles' || problem === 'frequencies' || problem === 'pols'}>
        <div className="fieldset">
          <Field group label={T.goalLabel}>
            <Toggle value={form.goal} onChange={(goal) => patch({ goal })} options={(['min', 'max', 'target'] as const).map((v) => ({ value: v, label: T.goals[v] }))} />
          </Field>
          {form.goal === 'target' && (
            <Field label={T.target}>
              <NumInput aria-label={T.target} value={form.target} onChange={(target) => patch({ target })} />
            </Field>
          )}
          <Field group label={T.statistic} hint={T.statisticHint[form.statistic]}>
            <Toggle value={form.statistic} onChange={(statistic) => patch({ statistic })} options={(['mean', 'p90', 'max'] as const).map((v) => ({ value: v, label: T.statistics[v] }))} />
          </Field>
          <Field group label={T.angles} hint={T.anglesHint}>
            <div className="grid-3">
              <NumInput aria-label={T.from} value={form.phiFrom} onChange={(phiFrom) => patch({ phiFrom })} invalid={problem === 'angles'} />
              <NumInput aria-label={T.to} value={form.phiTo} onChange={(phiTo) => patch({ phiTo })} invalid={problem === 'angles'} />
              <NumInput aria-label={T.step} value={form.phiStep} onChange={(phiStep) => patch({ phiStep })} invalid={problem === 'angles'} />
            </div>
          </Field>
          <Field group label={T.frequencies}>
            <div className="row wrap">
              {fam.frequencies_hz.map((f) => (
                <Check key={f} checked={form.frequencies.includes(f)} onChange={(on) => patch({ frequencies: fam.frequencies_hz.filter((x) => (x === f ? on : form.frequencies.includes(x))).slice(0, 8) })}>
                  {formatFrequency(f)}
                </Check>
              ))}
            </div>
          </Field>
          <Field group label={T.polarizations}>
            <div className="row wrap">
              {(['theta', 'phi'] as const).map((p) => (
                <Check key={p} checked={form.pols.includes(p)} onChange={(on) => patch({ pols: (['theta', 'phi'] as const).filter((x) => (x === p ? on : form.pols.includes(x))) })}>
                  {p === 'theta' ? i18n.demo.polTheta : i18n.demo.polPhi}
                </Check>
              ))}
            </div>
          </Field>
        </div>
      </Section>
      <Section id="variables" title={T.variables} value={T.nVariables(nOn, fam.params.length)} warn={problem === 'variables' || problem === 'bounds'}>
        <div className="fieldset">
          <div className="small muted">{T.variablesHint}</div>
          {groups.map(([g, ps]) => (
            <div key={g} className="opt-group">
              <Check checked={ps.every((p) => form.variables[p.name]?.on)} onChange={(on) => setAll(ps, on)}>
                <b>{g ? (i18n.demo.uav.groups[g] ?? g) : T.allVariables}</b>
              </Check>
              {ps.map((p) => {
                const v = form.variables[p.name];
                const s = inputScale(p);
                const shown = (x: number) => Number((x * s.factor).toFixed(s.digits));
                const label = labels[p.name] ?? p.name;
                return (
                  <div key={p.name} className={`opt-var ${v?.on ? '' : 'off'}`}>
                    <Check checked={!!v?.on} onChange={(on) => setVar(p.name, { on })}>
                      {label}
                    </Check>
                    {v?.on ? (
                      <div className="opt-range">
                        <NumInput aria-label={`${label} ${T.min}`} value={shown(v.lo)} onChange={(x) => setVar(p.name, { lo: x / s.factor })} invalid={v.lo < p.lo - 1e-9 || v.lo >= v.hi} />
                        <span>–</span>
                        <NumInput aria-label={`${label} ${T.max}`} value={shown(v.hi)} onChange={(x) => setVar(p.name, { hi: x / s.factor })} invalid={v.hi > p.hi + 1e-9 || v.lo >= v.hi} />
                        <span className="u">{s.unit}</span>
                      </div>
                    ) : (
                      <span className="small muted">{showParam(fam, p, form.base[p.name]) ?? i18n.demo.uav.none}</span>
                    )}
                  </div>
                );
              })}
            </div>
          ))}
        </div>
      </Section>
      <Section id="limits" title={T.limits} value={[form.keepVolume ? `${T.volumeShort} ≥ ${i18n.percent(String(form.volume))}` : null, form.trusted ? T.trustedShort : null].filter(Boolean).join(' · ') || i18n.common.none}>
        <div className="fieldset">
          <Check checked={form.keepVolume} onChange={(keepVolume) => patch({ keepVolume })}>
            {T.volume}
          </Check>
          {form.keepVolume && (
            <Field label={T.volumeLabel}>
              <NumInput aria-label={T.volumeLabel} value={form.volume} onChange={(volume) => volume > 0 && volume <= 200 && patch({ volume })} />
            </Field>
          )}
          <Check checked={form.trusted} onChange={(trusted) => patch({ trusted })}>
            {T.trusted}
          </Check>
          <div className="small muted">{T.trustedHint}</div>
          <Field label={T.limitDb} hint={model?.accuracy ? T.limitFromCard(formatNumber(model.accuracy.rms_db, 2)) : T.limitNone}>
            <input
              type="number"
              min={0.1}
              step={0.5}
              aria-label={T.limitDb}
              data-testid="opt-limit"
              value={form.limitDb ?? ''}
              onChange={(e) => patch({ limitDb: e.target.value === '' ? null : Number(e.target.value) })}
            />
          </Field>
        </div>
      </Section>
      <Section id="search" title={T.search} value={T.nDesigns(formatInt(evaluations(form.population, form.generations)))} warn={problem === 'size'}>
        <div className="fieldset">
          <Field label={T.name}>
            <input type="text" aria-label={T.name} value={form.name} maxLength={120} onChange={(e) => patch({ name: e.target.value })} />
          </Field>
          <div className="grid-2">
            <Field label={T.population}>
              <NumInput aria-label={T.population} value={form.population} onChange={(population) => patch({ population })} invalid={problem === 'size'} />
            </Field>
            <Field label={T.generations}>
              <NumInput aria-label={T.generations} value={form.generations} onChange={(generations) => patch({ generations })} invalid={problem === 'size'} />
            </Field>
          </div>
          <div className="small muted">{T.searchHint}</div>
        </div>
      </Section>
    </>
  );
  const footer = active ? (
    <button type="button" className="btn block" data-testid="opt-stop" disabled={busy} onClick={() => void act(() => stopOptimization(active.id))}>
      {T.stop}
    </button>
  ) : (
    <>
      {problem && <div className="small warn-text">{T.problems[problem]}</div>}
      <button type="button" className="btn primary block" data-testid="opt-start" disabled={busy || !!problem} onClick={() => void start()}>
        {T.start}
      </button>
    </>
  );
  const runFam = families.find((f) => f.id === run.data?.request.family) ?? null;
  return (
    <Workspace title={T.title} drawer={drawer} footer={footer} section={section} onSection={setSection} scroll>
      <div className="opt-stage">
        {error && (
          <div className="alert err" role="alert" data-testid="opt-error">
            {error}
          </div>
        )}
        {id ? (
          run.data ? (
            <RunView key={run.data.id} run={run.data} fam={runFam} onBack={() => navigate('/optimizasyon')} act={act} busy={busy} />
          ) : run.isError ? (
            <div className="alert err">{errorText(run.error)}</div>
          ) : (
            <Loading />
          )
        ) : (
          <History runs={runs.data ?? []} loading={runs.isLoading} act={act} />
        )}
      </div>
    </Workspace>
  );
}

function History({ runs, loading, act }: { runs: import('../api/optimize').OptimizeRunInfo[]; loading: boolean; act: (fn: () => Promise<unknown>) => Promise<void> }) {
  const i18n = useT();
  const T = i18n.optimize;
  const navigate = useGo();
  if (loading) return <Loading />;
  if (!runs.length)
    return (
      <div className="opt-intro">
        <h2>{T.emptyTitle}</h2>
        <ol>
          {T.steps.map((s) => (
            <li key={s}>{s}</li>
          ))}
        </ol>
      </div>
    );
  return (
    <>
      <h2>{T.history}</h2>
      <table className="table" data-testid="opt-history">
        <thead>
          <tr>
            <th>{T.name}</th>
            <th>{T.goal}</th>
            <th className="num">{T.startValue}</th>
            <th className="num">{T.bestValue}</th>
            <th>{T.state}</th>
            <th>{T.date}</th>
            <th aria-label={i18n.shell.more} />
          </tr>
        </thead>
        <tbody>
          {runs.map((r) => (
            <tr key={r.id} onClick={() => navigate(`/optimizasyon/${r.id}`)}>
              <td>{r.name || bt(r.family_name)}</td>
              <td className="muted">
                {T.goals[r.request.goal]} · {r.request.phi_from}–{r.request.phi_to}°
              </td>
              <td className="num">{db(r.base?.value_dbsm)}</td>
              <td className="num">{db(r.best?.value_dbsm)}</td>
              <td>{r.state === 'running' ? `${T.states.running} · ${i18n.percent(String(Math.round((100 * r.evaluated) / Math.max(1, r.total))))}` : T.states[r.state]}</td>
              <td className="muted">{formatDateTime(r.created_at)}</td>
              <td className="num" onClick={(e) => e.stopPropagation()}>
                {r.state !== 'running' && (
                  <button
                    type="button"
                    className="btn sm ghost reveal"
                    onClick={() => {
                      if (window.confirm(T.deleteConfirm)) void act(() => deleteOptimization(r.id));
                    }}
                  >
                    {i18n.common.delete}
                  </button>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  );
}

function RunView({ run, fam, onBack, act, busy }: { run: OptimizeRun; fam: DemoFamily | null; onBack: () => void; act: (fn: () => Promise<unknown>) => Promise<void>; busy: boolean }) {
  const i18n = useT();
  const T = i18n.optimize;
  const labels = useLabels();
  const navigate = useGo();
  const [sel, setSel] = useState<number | null>(null);
  const [marked, setMarked] = useState<number[]>([]);
  const [refine, setRefine] = useState(false);
  const chosen = run.top.find((t) => t.n === sel) ?? run.top[0] ?? null;
  const running = run.state === 'running';
  const base = run.base;
  const checked = new Map(run.verifications.map((v) => [v.n, v]));
  const gain = chosen?.value_dbsm != null && base?.value_dbsm != null ? chosen.value_dbsm - base.value_dbsm : null;
  const vb = checked.get(0)?.solver_dbsm;
  const vc = chosen ? checked.get(chosen.n)?.solver_dbsm : undefined;
  const label = (n: number) => (n === 0 ? T.startDesign : T.designN(n));
  const verify = (ns: number[]) => act(() => verifyDesigns(run.id, ns, refine));
  // solved designs only: a design the solver has not computed is never the "best verified"
  const solved = run.verifications.filter((v) => v.n !== 0 && v.solver_dbsm != null);
  const score = (db_: number) => (run.request.goal === 'min' ? db_ : run.request.goal === 'max' ? -db_ : Math.abs(db_ - (run.request.target_dbsm ?? 0)));
  const bestSolved = solved.length ? solved.reduce((a, b) => (score(b.solver_dbsm!) < score(a.solver_dbsm!) ? b : a)) : null;
  const disagree = run.verifications.filter((v) => v.agrees === false || !!v.not_converged);
  const best = run.top.slice(0, 3).map((t) => t.n);
  const pending = [0, ...(marked.length ? marked : best)].filter((n) => !checked.has(n));

  // the finer mesh can still be asked for after the designs were solved
  const refineTarget = (marked.length ? marked : best).find((n) => n !== 0);
  const canRefine = refineTarget !== undefined && !checked.get(refineTarget)?.refined;

  const csv = () => {
    if (!fam) return;
    const rows = [...(base ? [{ label: label(0), design: base, solver: checked.get(0)?.solver_dbsm }] : []), ...run.top.map((t) => ({ label: label(t.n), design: t, solver: checked.get(t.n)?.solver_dbsm }))];
    downloadBlob(new Blob(['\ufeff', designsCsv(fam, rows, labels)], { type: 'text/csv;charset=utf-8' }), `${(run.name || 'optimizasyon').replace(/[^\p{L}\p{N}_-]+/gu, '-')}.csv`);
  };

  return (
    <>
      <div className="opt-head">
        <button type="button" className="btn sm ghost" onClick={onBack}>
          ‹ {T.history}
        </button>
        <h2>{run.name || bt(run.family_name)}</h2>
        <span className="muted" data-testid="opt-state">
          {running && <Spinner />} {running && run.stage === 'model' ? T.loadingModel : T.states[run.state]}
          {run.reason && !running ? ` · ${T.reasons[run.reason]}` : ''}
        </span>
        <span className="spacer" />
        {!running && base && <ReportMenu target={{ kind: 'search', id: run.id, familyName: run.family_name, labels: (lang) => groupedLabels(lang, fam) }} />}
      </div>
      {run.error && <div className="alert err">{bt(run.error)}</div>}
      {running && (
        <div className="stack" style={{ gap: 6 }}>
          <ProgressBar label={i18n.a11y.search} fraction={run.evaluated / Math.max(1, run.total)} />
          <div className="small muted">
            {T.progress(formatInt(run.evaluated), formatInt(run.total), run.generation + 1)}
            {run.seconds_left != null ? ` · ${T.left(formatDuration(run.seconds_left))}` : ''}
          </div>
        </div>
      )}
      <div className="opt-stats">
        <Stat label={T.startValue} value={db(base?.value_dbsm)} unit="dBsm" />
        <Stat label={chosen && run.best && chosen.n !== run.best.n ? T.designN(chosen.n) : T.bestValue} value={db(chosen?.value_dbsm)} unit="dBsm" testId="opt-best" />
        <Stat label={T.changeModel} value={gain == null ? '–' : signed(gain)} unit="dB" note={T.byModel} />
        <Stat label={T.changeSolver} value={vb != null && vc != null ? signed(vc - vb) : '–'} unit="dB" note={vb != null && vc != null ? T.bySolver : T.notChecked} testId="opt-solver-gain" />
      </div>
      <ModelNote accuracy={fam?.models.find((m) => m.path === run.request.model)?.accuracy} />
      {disagree.length > 0 && (
        <div className="stack" style={{ gap: 4 }} role="alert" data-testid="opt-disagree">
          {disagree.map((v) => (
            <div key={v.n} className="alert err">
              {v.not_converged
                ? T.notConverged(label(v.n))
                : T.disagree(label(v.n), formatNumber(Math.abs(v.difference_db!), 2), formatNumber(v.limit_db!, 2))}
            </div>
          ))}
        </div>
      )}
      {bestSolved && (
        <div className="small" data-testid="opt-best-solved">
          {T.bestSolved(label(bestSolved.n), db(bestSolved.solver_dbsm, 2))}
        </div>
      )}
      {solved.length > 0 && solved.every((v) => v.limit_db == null) && <div className="small muted">{T.noVerdict}</div>}
      <div className="opt-grid">
        <section>
          <h3>{T.progressTitle}</h3>
          <ProgressChart run={run} selected={chosen?.n ?? null} />
        </section>
        <section>
          <h3>{T.curveTitle(run.request.frequencies_hz.length * run.request.polarizations.length > 1)}</h3>
          <CurveChart phi={run.phi_deg} base={base} chosen={chosen} check={chosen ? checked.get(chosen.n) : undefined} baseCheck={checked.get(0)} label={chosen ? label(chosen.n) : ''} />
        </section>
      </div>
      {fam && base && chosen && (
        <div className="opt-shapes">
          <Shape fam={fam} design={base} title={label(0)} slot="a" />
          <Shape fam={fam} design={chosen} title={label(chosen.n)} slot="b" />
          <ParamTable fam={fam} run={run} base={base} chosen={chosen} labels={labels} />
        </div>
      )}
      {run.top.length > 0 && (
        <section className="stack" style={{ gap: 10 }}>
          <div className="row wrap">
            <h3>{T.designs}</h3>
            <span className="spacer" />
            <button type="button" className="btn sm" onClick={csv} disabled={!fam}>
              {T.csv}
            </button>
            {chosen && fam && (
              <button
                type="button"
                className="btn sm"
                data-testid="opt-open"
                onClick={() => navigate('/tasarim', { state: { family: fam.id, model: run.request.model, params: chosen.params } satisfies OptimizeStart })}
              >
                {T.open(label(chosen.n))}
              </button>
            )}
            <button type="button" className="btn sm primary" data-testid="opt-verify" disabled={busy || !(pending.length || (refine && canRefine))} title={T.verifyHint} onClick={() => void verify(pending.length ? pending : [refineTarget!])}>
              {T.verify(pending.filter((n) => n !== 0).length)}
            </button>
          </div>
          <div className="small muted">{T.verifyHint}</div>
          <Check checked={refine} onChange={setRefine}>
            {T.refine}
          </Check>
          <div style={{ overflowX: 'auto' }}>
            <table className="table" data-testid="opt-designs">
              <thead>
                <tr>
                  <th aria-label={T.pick} />
                  <th>{T.designCol}</th>
                  <th className="num">{T.modelCol}</th>
                  <th className="num">{T.solverCol}</th>
                  <th className="num">{T.volumeCol}</th>
                  <th>{T.coverageCol}</th>
                </tr>
              </thead>
              <tbody>
                {base && <Row d={base} base={base} label={label(0)} v={checked.get(0)} selected={false} />}
                {run.top.map((t) => (
                  <Row
                    key={t.n}
                    d={t}
                    base={base}
                    label={label(t.n)}
                    v={checked.get(t.n)}
                    selected={chosen?.n === t.n}
                    onSelect={() => setSel(t.n)}
                    marked={marked.includes(t.n)}
                    onMark={(on) => setMarked((m) => (on ? [...m, t.n].slice(-9) : m.filter((x) => x !== t.n)))}
                  />
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </>
  );
}

function Stat(props: { label: string; value: string; unit: string; note?: string; testId?: string }) {
  return (
    <div className="opt-stat" data-testid={props.testId}>
      <div className="l">{props.label}</div>
      <div className="v">
        {props.value} <span>{props.unit}</span>
      </div>
      {props.note && <div className="n">{props.note}</div>}
    </div>
  );
}

function Row(props: { d: FoundDesign; base: FoundDesign | null; label: string; v?: Verification; selected: boolean; onSelect?: () => void; marked?: boolean; onMark?: (on: boolean) => void }) {
  const i18n = useT();
  const T = i18n.optimize;
  const { d, v } = props;
  return (
    <tr className={props.selected ? 'on' : ''} onClick={props.onSelect} style={props.onSelect ? undefined : { cursor: 'default' }}>
      <td style={{ width: 28 }} onClick={(e) => e.stopPropagation()}>
        {props.onMark && !v && <input type="checkbox" aria-label={`${T.pick}: ${props.label}`} checked={!!props.marked} onChange={(e) => props.onMark!(e.target.checked)} />}
      </td>
      <td>{props.label}</td>
      <td className="num">{db(d.value_dbsm, 2)}</td>
      <td className="num">
        {!v ? (
          '–'
        ) : v.solver_dbsm != null ? (
          <>
            {db(v.solver_dbsm, 2)} <span className="muted small">({T.off(signed((v.model_dbsm ?? NaN) - v.solver_dbsm, 2))})</span>
            {v.agrees != null && (
              <span className={v.agrees ? 'small muted' : 'small warn-text'} data-testid="opt-verdict">
                {' '}
                {v.agrees ? T.agrees : T.disagrees}
              </span>
            )}
            {v.refined && (
              <div className="small muted" data-testid="opt-refined">
                {v.refined.change_db != null ? T.refined(signed(v.refined.change_db, 2)) : T.refining}
              </div>
            )}
          </>
        ) : v.state === 'running' ? (
          T.solving(i18n.percent(String(Math.round(100 * v.fraction))))
        ) : (
          <span title={v.error ?? undefined} className={v.state === 'queued' ? 'muted' : 'warn-text'}>
            {T.checkStates[v.state]}
          </span>
        )}
      </td>
      <td className="num">{d.volume != null && props.base?.volume ? i18n.percent(((100 * d.volume) / props.base.volume).toFixed(0)) : '–'}</td>
      <td className={d.coverage != null && d.coverage > 1.25 ? 'warn-text' : 'muted'}>{d.coverage == null ? '–' : d.coverage <= 1 ? T.coverage.inside : d.coverage <= 1.25 ? T.coverage.edge : T.coverage.outside}</td>
    </tr>
  );
}

function ProgressChart({ run, selected }: { run: OptimizeRun; selected: number | null }) {
  const T = useT().optimize;
  const theme = useUi((s) => s.theme);
  const plot = useMemo(() => {
    const c = PLOT_COLORS[theme];
    const pts = run.points;
    const goal = run.request.goal;
    const target = run.request.target_dbsm ?? 0;
    const score = (y: number) => (goal === 'min' ? y : goal === 'max' ? -y : Math.abs(y - target));
    let b = run.base?.value_dbsm ?? null;
    const bx = b == null ? [] : [0];
    const by = b == null ? [] : [b];
    for (const [n, y] of pts) {
      if (b == null || score(y) < score(b)) b = y;
      bx.push(n);
      by.push(b);
    }
    const sel = pts.find((p) => p[0] === selected);
    const data: Data[] = [
      { type: 'scatter', mode: 'markers', x: pts.map((p) => p[0]), y: pts.map((p) => p[1]), name: T.allDesigns, marker: { size: 5, color: c.dim, opacity: 0.45 }, hovertemplate: '%{x}: %{y:.2f} dBsm<extra></extra>' } as Data,
      { type: 'scatter', mode: 'lines', x: bx, y: by, name: T.bestSoFar, line: { color: c.series[1], width: 2.4, shape: 'hv' }, hovertemplate: '%{y:.2f} dBsm<extra></extra>' } as Data,
    ];
    if (sel) data.push({ type: 'scatter', mode: 'markers', x: [sel[0]], y: [sel[1]], showlegend: false, marker: { size: 11, color: c.series[1], line: { color: c.paper, width: 2 } }, hoverinfo: 'skip' } as Data);
    const line = (y: number) => ({ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: y, y1: y, line: { color: c.dim, width: 1, dash: 'dot' } });
    const layout = {
      xaxis: { title: { text: T.designAxis }, zeroline: false, rangemode: 'tozero' },
      yaxis: { title: { text: 'RCS (dBsm)' }, zeroline: false },
      shapes: [run.base?.value_dbsm != null ? line(run.base.value_dbsm) : null, goal === 'target' ? line(target) : null].filter(Boolean),
      margin: { l: 58, r: 12, t: 30, b: 42 },
    } as Partial<Layout>;
    return { data, layout };
  }, [run, selected, theme, T]);
  return <PlotlyChart data={plot.data} layout={plot.layout} height={270} testId="opt-progress" />;
}

function CurveChart(props: { phi: number[]; base: FoundDesign | null; chosen: FoundDesign | null; check?: Verification; baseCheck?: Verification; label: string }) {
  const T = useT().optimize;
  const theme = useUi((s) => s.theme);
  const plot = useMemo(() => {
    const c = PLOT_COLORS[theme];
    const s = (y: number[] | null, name: string, color: string, width: number, dash?: string) =>
      y ? [{ type: 'scatter', mode: y.length > 1 ? 'lines' : 'markers', x: props.phi, y, name, line: { color, width, dash }, marker: { color }, hovertemplate: '%{y:.1f} dBsm' } as Data] : [];
    return {
      data: [
        ...s(meanCurve(props.base?.curves), T.startDesign, c.dim, 1.6),
        ...s(meanCurve(props.baseCheck?.curves), T.curveSolver(T.startDesign), c.dim, 1.4, 'dash'),
        ...s(meanCurve(props.chosen?.curves), T.curveModel(props.label), c.series[1], 2.2),
        ...s(meanCurve(props.check?.curves), T.curveSolver(props.label), c.series[1], 1.8, 'dash'),
      ],
      layout: { xaxis: { title: { text: T.angleAxis }, zeroline: false }, yaxis: { title: { text: 'RCS (dBsm)' }, zeroline: false }, hovermode: 'x unified', margin: { l: 58, r: 12, t: 30, b: 42 } } as Partial<Layout>,
    };
  }, [props.phi, props.base, props.chosen, props.check, props.baseCheck, props.label, theme, T]);
  return <PlotlyChart data={plot.data} layout={plot.layout} height={270} testId="opt-curve" />;
}

function Shape(props: { fam: DemoFamily; design: FoundDesign; title: string; slot: string }) {
  return props.fam.kind === 'remesh' ? <RemeshedShape {...props} /> : <MorphedShape {...props} />;
}

function MorphedShape({ fam, design, title }: { fam: DemoFamily; design: FoundDesign; title: string }) {
  const base = useDemoBaseMesh(fam.id);
  const morph = useDemoMorph(fam.id, design.params);
  return <ShapeScene mesh={base.data ?? null} vertices={morph.data?.vertices ?? null} title={title} />;
}

function RemeshedShape({ fam, design, title, slot }: { fam: DemoFamily; design: FoundDesign; title: string; slot: string }) {
  const s = useShape(fam.id, design.params, `${client}${slot}`);
  return <ShapeScene mesh={s.mesh} vertices={null} title={title} />;
}

function ShapeScene({ mesh, vertices, title }: { mesh: import('../api/types').MeshData | null; vertices: Float32Array | null; title: string }) {
  const bounds = useMemo(() => (mesh ? computeBounds(mesh.vertices) : null), [mesh]);
  // the camera stays when another design is chosen, so that the shapes can be compared
  const cam = useRef<ReturnType<typeof computeBounds> | null>(null);
  useEffect(() => {
    if (bounds && !cam.current) cam.current = { ...bounds, radius: bounds.radius * 0.8 };
  }, [bounds]);
  return (
    <div className="opt-shape">
      {mesh && bounds ? (
        <DemoScene base={mesh} bounds={bounds} cameraBounds={cam.current ?? { ...bounds, radius: bounds.radius * 0.8 }} vertices={vertices} colors={null} gizmo={false} overlay={<StageTitle title={title} />} />
      ) : (
        <Loading />
      )}
    </div>
  );
}

function ParamTable({ fam, run, base, chosen, labels }: { fam: DemoFamily; run: OptimizeRun; base: FoundDesign; chosen: FoundDesign; labels: Record<string, string> }) {
  const i18n = useT();
  const T = i18n.optimize;
  const vars = new Map(run.request.variables.map((v) => [v.name, v]));
  const ps = fam.params.filter((p) => vars.has(p.name));
  const rel = (p: DemoParamSpec) => Math.abs(chosen.params[p.name] - base.params[p.name]) / (p.hi - p.lo || 1);
  const sorted = [...ps].sort((a, b) => rel(b) - rel(a));
  return (
    <div className="opt-params">
      <table className="table" data-testid="opt-params">
        <thead>
          <tr>
            <th>{T.parameter}</th>
            <th className="num">{T.startDesign}</th>
            <th className="num">{T.designN(chosen.n)}</th>
          </tr>
        </thead>
        <tbody>
          {sorted.map((p) => (
            <tr key={p.name} style={{ cursor: 'default' }}>
              <td>{labels[p.name] ?? p.name}</td>
              <td className="num muted">{showParam(fam, p, base.params[p.name]) ?? i18n.demo.uav.none}</td>
              <td className="num">{showParam(fam, p, chosen.params[p.name]) ?? i18n.demo.uav.none}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
