/**
 * Live design of the parametric UAV (families of kind "remesh"). While the sliders move, a coarse grey shape follows; the
 * main button makes the real mesh on the server and runs the model on it. A design of the data set shows the stored solver
 * result next to the model, at the angles the solver has solved.
 */
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { bt, getLocale, useT } from '../../i18n';
import { ApiError } from '../../api/client';
import { paramsKey, type DemoFamily, type DemoParamSpec, type DemoRcsCut } from '../../api/demo';
import {
  getUavRandom,
  useUavCheck,
  useUavCurrent,
  useUavDesigns,
  useUavFinished,
  useUavMesh,
  useUavResults,
  useUavWarmup,
  type UavStage,
} from '../../api/uav';
import type { Polarization } from '../../api/types';
import { Colorbar } from '../../components/Colorbar';
import { Dock, Section, StageTitle, Workspace } from '../../components/Shell';
import { Field, Loading, ProgressBar, Spinner, Toggle } from '../../components/ui';
import { colorizeToBytes, normalizeValues } from '../../lib/colormap';
import { absoluteParam, clampParams, defaults, interpAt, sliderStep } from '../../lib/demo';
import { formatFrequency } from '../../lib/format';
import { usePrefs, useUi } from '../../store/ui';
import { computeBounds, type Bounds } from '../../three/meshUtils';
import { DemoScene } from './DemoScene';
import { RcsCutChart } from './RcsCutChart';
import { errorText, ms, percentile, STAGE_VIEW, StageTools, useDebounced, useStageExport, useViews, withView, type StagePng } from './common';
import { useShape, useUavJob } from './useUav';

const PHI_DEBOUNCE_MS = 120;
const CHECK_DEBOUNCE_MS = 700;
const CUT_STEPS = [5, 2, 1, 0.5, 0.2];
const STAGES: UavStage[] = ['queue', 'mesh', 'model', 'features', 'geometry', 'currents', 'cut'];

const client = `p${Math.random().toString(36).slice(2, 12)}`;
const deg = (x: number) => `${Number(x.toFixed(1))}°`;
const dbsm = (x: number) => `${x.toFixed(1).replace('-', '−')} dBsm`;
const sec = (x: number) => (x < 0.95 ? `${Math.round(1000 * x)} ms` : `${x.toFixed(x < 9.95 ? 1 : 0)} s`);
const nearest = (xs: number[], x: number) => xs.reduce((b, y) => (Math.abs(y - x) < Math.abs(b - x) ? y : b), xs[0]);

export function UavDemo(props: { fam: DemoFamily; families: DemoFamily[]; onFamily: (id: string) => void; device: string }) {
  const i18n = useT();
  const T = i18n.demo;
  const U = T.uav;
  const { fam } = props;
  const qc = useQueryClient();
  const cmap = usePrefs((s) => s.colormap);
  const theme = useUi((s) => s.theme);
  const [modelSel, setModelSel] = useState<string | undefined>(undefined);
  const model = modelSel === undefined ? (fam.models[0]?.path ?? null) : modelSel || null;
  const modelInfo = fam.models.find((m) => m.path === model) ?? null;
  const [startId, setStartId] = useState<string | null>(fam.default_design ?? null);
  const [raw, setRaw] = useState<Record<string, number>>(() => defaults(fam.params));
  const pkey = paramsKey(clampParams(fam.params, raw));
  const params = useMemo(() => clampParams(fam.params, raw), [pkey]); // eslint-disable-line react-hooks/exhaustive-deps
  const [freq, setFreq] = useState(fam.frequencies_hz[Math.floor((fam.frequencies_hz.length - 1) / 2)] ?? 1e9);
  const [pol, setPol] = useState<Polarization>('theta');
  const grid = fam.phi_deg;
  const phiLo = grid[0] ?? 0;
  const phiHi = grid[grid.length - 1] ?? 180;
  const phiStep = grid.length > 1 ? Number(((phiHi - phiLo) / (grid.length - 1)).toPrecision(6)) : 1;
  const [phi, setPhi] = useState(() => (grid.length ? nearest(grid, 30) : 30));
  const [cutStep, setCutStep] = useState(props.device.startsWith('cuda') ? 1 : 5);
  const [section, setSection] = useState<string | null>('design');
  const [stageView, setStageView] = useState(STAGE_VIEW);
  const { layout, db, range, scaleMode, fixedMax } = stageView;
  const [solverSide, setSolverSide] = useState(true);
  const [chartView, setChartView] = useState<'polar' | 'cartesian'>('cartesian');
  const [showDiff, setShowDiff] = useState(false);
  const [diffScale, setDiffScale] = useState<'same' | 'own'>('same');
  const thetaDeg = fam.theta_deg[0] ?? 90;

  // ---- the design: a start (from the data set or at random) and what the sliders made of it
  const designs = useUavDesigns(fam.id, model);
  const list = designs.data?.designs ?? [];
  const startAt = list.findIndex((d) => d.id === startId);
  const startParams = useRef(params);
  const [start, setStart] = useState(pkey); // paramsKey of the starting point
  const changed = pkey !== start;
  const source = startId && !changed ? startId : null; // the design of the data set that is shown unchanged
  const [frame, setFrame] = useState<{ n: number; bounds: Bounds } | null>(null);
  const [frameN, setFrameN] = useState(0);
  const load = (p: Record<string, number>, id: string | null) => {
    const q = clampParams(fam.params, p);
    startParams.current = q;
    setStart(paramsKey(q));
    setRaw(q);
    setStartId(id);
    setFrameN((n) => n + 1);
  };
  const stepStart = (d: number) => {
    if (!list.length) return;
    const x = list[((startAt < 0 && d < 0 ? 0 : startAt) + d + list.length) % list.length];
    load(x.params, x.id);
  };
  const [randomErr, setRandomErr] = useState<string | null>(null);
  const random = async () => {
    try {
      setRandomErr(null);
      load((await getUavRandom(fam.id)).params, null);
    } catch (e) {
      setRandomErr(errorText(e));
    }
  };

  const warm = useUavWarmup(fam.id, model);
  const shape = useShape(fam.id, params, client);
  const results = useUavResults(fam.id, source);
  const fi = Math.max(0, fam.frequencies_hz.indexOf(freq));
  const solved = results.data?.design === source ? (results.data?.results[fi]?.pols[pol] ?? null) : null;
  const solvedPhi = useMemo(() => (solved ? solved.phi_deg.filter((_, i) => solved.current[i]) : []), [solved]);
  // a design of the data set opens at an angle the solver has solved, so that both results can be seen at once
  const opened = useRef<string | null>(null);
  useEffect(() => {
    if (!source) opened.current = null;
    if (!source || !solvedPhi.length || opened.current === source) return;
    opened.current = source;
    setPhi((x) => nearest(solvedPhi, x));
  }, [source, solvedPhi]);

  // ---- results: designs in the memory of the server, and the job that makes a new one
  const finished = useUavFinished(fam.id);
  const recent = finished.data?.designs ?? [];
  const usable = (f: (typeof recent)[number]) => (model ? f.runs.includes(model) : !!f.design);
  const entry = recent.find((f) => usable(f) && paramsKey(f.params) === pkey) ?? null;
  const { job, owner, error: startError, starting, start: startJob, cancel } = useUavJob();
  const running = job?.state === 'running';
  const mine = `${pkey}|${model ?? ''}`;
  const jobHere = !!job && owner === mine;
  const wish = `${mine}|${freq}|${pol}|${cutStep}`;
  const asked = useRef<string | null>(null);
  const compute = () => {
    asked.current = wish;
    void startJob({ family: fam.id, params, model, frequency_hz: freq, pol, step_deg: cutStep, client }, mine);
  };
  const refreshFinished = () => void qc.invalidateQueries({ queryKey: ['demo', 'uav', 'finished', fam.id] });
  useEffect(() => {
    if (job?.ready) refreshFinished();
  }, [job?.id, job?.ready, job?.stage === 'cut']); // eslint-disable-line react-hooks/exhaustive-deps
  // the design is there already: another polarisation, frequency or step only needs its RCS cut
  useEffect(() => {
    if (model && asked.current !== wish && (entry || (jobHere && running)) && !(running && !jobHere)) compute();
  }, [wish, !!entry, running]); // eslint-disable-line react-hooks/exhaustive-deps

  const debPhi = useDebounced(phi, PHI_DEBOUNCE_MS);
  const cur = useUavCurrent(entry ? { key: entry.key, model, frequency_hz: freq, phi_deg: debPhi, pol } : null);
  useEffect(() => {
    if (cur.error instanceof ApiError && cur.error.status === 404) refreshFinished();
  }, [cur.error]); // eslint-disable-line react-hooks/exhaustive-deps
  const mesh = useUavMesh(entry?.key ?? null);

  const checkKey = useDebounced(pkey, CHECK_DEBOUNCE_MS);
  const check = useUavCheck(fam.id, params, pkey, client, checkKey === pkey && shape.key === pkey && !shape.error && !source && !entry);
  const invalid = shape.key === pkey && shape.error ? shape.error : check.data?.ok === false ? bt(check.data.error ?? '') : null;

  // ---- what the stage shows
  const curData = entry && cur.data?.meta.key === entry.key && (cur.data.meta.model?.path ?? null) === model ? cur.data : null;
  const real = entry && mesh.data && curData ? mesh.data : null;
  const body = real ?? shape.mesh;
  const nt = body ? body.triangles.length / 3 : 0;
  const bounds = useMemo(() => (body ? computeBounds(body.vertices) : null), [body]);
  // the camera stays while the sliders move; a new starting point is framed again
  useEffect(() => {
    if (shape.mesh && shape.key === pkey && !shape.error && frame?.n !== frameN) setFrame({ n: frameN, bounds: computeBounds(shape.mesh.vertices) });
  }, [shape, pkey, frameN, frame]);
  const ref = curData?.meta.reference ?? null;
  const showRef = !!(real && model && solverSide && ref && curData?.refCurrent);
  const values = real ? (curData?.current ?? (model ? undefined : curData?.refCurrent)) : undefined;
  const camBounds = useMemo(() => {
    const b = frame?.bounds ?? bounds;
    return b ? { ...b, radius: b.radius * (layout === 'three' ? 1.02 : showRef ? 0.92 : 0.68) } : null;
  }, [frame, bounds, layout, showRef]);

  const autoMax = useMemo(() => {
    const v = curData?.current ?? curData?.refCurrent;
    return v?.length ? percentile(v, 0.98) : null;
  }, [curData]);
  const scaleMax = scaleMode === 'fixed' && fixedMax ? fixedMax : autoMax;
  const paint = (v: Float32Array | undefined, max: number | null) =>
    v && max && v.length === nt ? colorizeToBytes(normalizeValues(v, db ? 'db' : 'linear', 0, max, range).norm, cmap) : null;
  const colors = useMemo(() => paint(values, scaleMax), [values, scaleMax, db, range, nt, cmap]); // eslint-disable-line react-hooks/exhaustive-deps
  const refColors = useMemo(() => (showRef ? paint(curData?.refCurrent, scaleMax) : null), [showRef, curData, scaleMax, db, range, nt, cmap]); // eslint-disable-line react-hooks/exhaustive-deps
  const diffOn = showDiff && !!model;
  const diff = diffOn && real ? (curData?.meta.diff ?? null) : null;
  const diffMax = useMemo(() => {
    if (!diffOn || diffScale === 'same') return scaleMax;
    return curData?.diffCurrent?.length ? percentile(curData.diffCurrent, 0.98) : null;
  }, [diffOn, diffScale, curData, scaleMax]);
  const diffColors = useMemo(() => (diffOn ? paint(curData?.diffCurrent, diffMax) : null), [diffOn, curData, diffMax, db, range, nt, cmap]); // eslint-disable-line react-hooks/exhaustive-deps

  // ---- RCS cut: from the job, as far as it has come
  const cut: DemoRcsCut | null = jobHere && entry && job?.cut && job.cut.pol === pol && job.cut.frequency_hz === freq ? job.cut : null;
  const [pinned, setPinned] = useState<{ rcs: DemoRcsCut; freq: number; pol: Polarization; model: string } | null>(null);
  const pin = pinned && pinned.freq === freq && pinned.pol === pol && pinned.model === model ? pinned.rcs : null;
  const atPhi = curData && Math.abs(curData.meta.phi_deg - phi) < 1e-6 && curData.meta.pol === pol ? curData.meta : null;
  const sigma = atPhi?.sigma_dbsm ?? (cut && !running ? interpAt(cut.phi_deg, cut.co_dbsm, phi) : null);
  const solvedAt = solved ? solved.phi_deg.findIndex((x) => Math.abs(x - phi) < 1e-3) : -1;
  const sigmaRef = solvedAt >= 0 ? solved!.co_dbsm[solvedAt] : null;
  const pinSigma = pin ? interpAt(pin.phi_deg, pin.co_dbsm, phi) : null;
  const signed = (x: number) => `${x > 0 ? '+' : x < 0 ? '−' : ''}${Math.abs(x).toFixed(1)}`;

  // ---- PNG export
  const viewersRef = useRef<HTMLDivElement>(null);
  const chartRef = useRef<HTMLDivElement>(null);
  const [exportState, runExport] = useStageExport();
  const views = useViews(layout);
  const solverTitle = U.solver(ref?.design ?? '');
  const bodyTitle = !real ? U.preview : model ? T.modelCurrent : solverTitle;
  const show = (p: DemoParamSpec) => absoluteParam(params[p.name], p) ?? U.none;
  const png: StagePng = {
    viewers: viewersRef,
    chart: chartRef,
    columns: layout === 'three' ? 3 : showRef ? 2 : 1,
    theme,
    colormap: cmap,
    view: stageView,
    scaleMax: colors ? scaleMax : null,
    chartTitle: T.rcsTitle(thetaDeg.toFixed(0)),
    caption: [
      `${T.captionModel}: ${real && modelInfo ? modelInfo.name : T.captionNone} · ${T.frequency} ${formatFrequency(freq)} · ${T.polarization} ${pol === 'theta' ? T.polTheta : T.polPhi} · ` +
        `φ = ${deg(phi)} (θ = ${deg(thetaDeg)}) · ${source ?? U.startCustom}`,
      fam.params.map((p) => `${U.labels[p.name] ?? p.name} ${show(p)}`).join(' · '),
    ],
    stem: ['uav', layout === 'three' ? '3view' : null, real ? modelInfo?.name : 'shape', source, `${(freq / 1e9).toFixed(2)}GHz`, `phi${Number(phi.toFixed(1))}`, pol],
  };

  // ------------------------------------------------------------------------------------------ left drawer
  const set = (name: string, v: number) => setRaw((r) => ({ ...clampParams(fam.params, r), [name]: v }));
  const groups = useMemo(() => {
    const m = new Map<string, DemoParamSpec[]>();
    for (const p of fam.params) m.set(p.group ?? 'other', [...(m.get(p.group ?? 'other') ?? []), p]);
    return [...m.entries()].sort((a, b) => Object.keys(U.groups).indexOf(a[0]) - Object.keys(U.groups).indexOf(b[0]));
  }, [fam.params, U]);
  const moved = (ps: DemoParamSpec[]) => ps.some((p) => Math.abs(params[p.name] - startParams.current[p.name]) > 1e-9);
  const splitTag = (s: string) => (s === 'train' ? '' : ` · ${s === 'val' ? U.startVal : s}`);
  const solvedPos = solvedPhi.findIndex((x) => Math.abs(x - phi) < 1e-3);
  const stepSolved = (d: number) => {
    const next = d > 0 ? solvedPhi.find((x) => x > phi + 1e-3) : [...solvedPhi].reverse().find((x) => x < phi - 1e-3);
    setPhi(next ?? (d > 0 ? solvedPhi[0] : solvedPhi[solvedPhi.length - 1]));
  };
  const solvedNav = solvedPhi.length > 0 && (
    <div className="row wrap" data-testid="uav-solved">
      <button type="button" className="btn sm" data-testid="uav-solved-prev" onClick={() => stepSolved(-1)}>
        {U.prev}
      </button>
      <button type="button" className="btn sm" data-testid="uav-solved-next" onClick={() => stepSolved(1)}>
        {U.next}
      </button>
      <span className="small muted">{U.solvedPos(solvedPos < 0 ? 0 : solvedPos + 1, solvedPhi.length).replace(/^0 /, '– ')}</span>
    </div>
  );

  const drawer = (
    <>
      <Section id="design" title={T.design} value={`${startId ?? U.startCustom}${changed ? ` · ${U.changed}` : ''}`}>
        <div className="fieldset">
          <Field label={T.family}>
            <select aria-label={T.family} data-testid="demo-family" value={fam.id} onChange={(e) => props.onFamily(e.target.value)}>
              {props.families.map((f) => (
                <option key={f.id} value={f.id}>
                  {bt(f.name)} — {f.n_designs} {T.designs}, N={f.n_unknowns}
                </option>
              ))}
            </select>
          </Field>
          <Field label={T.model}>
            <select aria-label={T.model} data-testid="demo-model" value={model ?? ''} onChange={(e) => setModelSel(e.target.value)}>
              <option value="">{T.captionNone}</option>
              {fam.models.map((m) => (
                <option key={m.path} value={m.path}>
                  {m.name} ({m.match ? T.match[m.match] : ''}
                  {m.val_loss != null ? ` · val ${m.val_loss.toPrecision(2)}` : ''})
                </option>
              ))}
            </select>
          </Field>
          <Field label={U.start}>
            <select
              aria-label={U.start}
              data-testid="uav-start"
              value={startId ?? ''}
              onChange={(e) => {
                const d = list.find((x) => x.id === e.target.value);
                if (d) load(d.params, d.id);
              }}
            >
              {startId === null && <option value="">{U.startCustom}</option>}
              {startId !== null && startAt < 0 && <option value={startId}>{startId}</option>}
              {list.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.id}
                  {splitTag(d.split)}
                </option>
              ))}
            </select>
          </Field>
          <div className="row wrap">
            <button type="button" className="btn sm" data-testid="uav-prev" disabled={!list.length} onClick={() => stepStart(-1)}>
              {U.prev}
            </button>
            <button type="button" className="btn sm" data-testid="uav-next" disabled={!list.length} onClick={() => stepStart(1)}>
              {U.next}
            </button>
            <button type="button" className="btn sm" data-testid="demo-random" onClick={() => void random()}>
              {U.random}
            </button>
          </div>
          {changed && (
            <button type="button" className="btn sm" style={{ alignSelf: 'flex-start' }} data-testid="demo-reset" onClick={() => load(startParams.current, startId)}>
              {U.resetAll}
            </button>
          )}
          {randomErr && <div className="alert err">{randomErr}</div>}
          <div className="small faint">
            {T.device}: {props.device.toUpperCase()}
          </div>
        </div>
      </Section>

      <Section id="wave" title={T.wave} value={`${formatFrequency(freq)} · φ ${deg(phi)} · ${pol === 'theta' ? 'θ' : 'φ'}`}>
        <div className="fieldset">
          <Field label={T.frequency}>
            <select aria-label={T.frequency} data-testid="demo-freq" value={freq} onChange={(e) => setFreq(Number(e.target.value))}>
              {fam.frequencies_hz.map((f) => (
                <option key={f} value={f}>
                  {formatFrequency(f)}
                </option>
              ))}
            </select>
          </Field>
          <Field group label={T.polarization}>
            <Toggle value={pol} onChange={setPol} options={[{ value: 'theta', label: T.polTheta }, { value: 'phi', label: T.polPhi }]} />
          </Field>
          <Field label={`${T.incidence}: ${deg(phi)}`}>
            <input
              type="range"
              className="accent"
              aria-label={T.incidence}
              data-testid="demo-phi"
              min={phiLo}
              max={phiHi}
              step={phiStep}
              value={phi}
              onChange={(e) => setPhi(Number(e.target.value))}
            />
          </Field>
          {solvedNav && (
            <Field group label={U.solvedAngles}>
              {solvedNav}
            </Field>
          )}
          {model && (
            <Field label={U.cutStep} hint={U.cutStepHint}>
              <select aria-label={U.cutStep} data-testid="uav-cut-step" value={cutStep} onChange={(e) => setCutStep(Number(e.target.value))}>
                {CUT_STEPS.map((s) => (
                  <option key={s} value={s}>
                    {deg(s)}
                  </option>
                ))}
              </select>
            </Field>
          )}
        </div>
      </Section>

      {groups.map(([g, ps]) => (
        <Section key={g} id={`g-${g}`} title={U.groups[g] ?? g} value={moved(ps) ? U.changed : undefined} testId={`uav-group-${g}`}>
          <div className="fieldset">
            {ps.map((p) => (
              <label className="param" key={p.name}>
                <span>{U.labels[p.name] ?? p.name}</span>
                <span className="v">{show(p)}</span>
                <input
                  type="range"
                  aria-label={`${U.groups[g] ?? g}: ${U.labels[p.name] ?? p.name}`}
                  data-testid={`demo-param-${p.name}`}
                  min={p.lo}
                  max={p.hi}
                  step={sliderStep(p)}
                  value={params[p.name]}
                  onChange={(e) => set(p.name, Number(e.target.value))}
                />
              </label>
            ))}
          </div>
        </Section>
      ))}

      <Section id="compare" title={T.compareTitle} value={!source ? U.none : solverSide ? i18n.shell.on : i18n.shell.off}>
        <div className="fieldset">
          <label className="check">
            <input type="checkbox" data-testid="demo-compare" checked={solverSide} onChange={(e) => setSolverSide(e.target.checked)} />
            <span>{U.solverSide}</span>
          </label>
          {source ? solvedNav || (solved && <div className="small muted">{U.solvedNone}</div>) : <div className="small muted">{U.solvedOnly}</div>}
        </div>
      </Section>

      <Section id="recent" title={U.recent} value={recent.length || U.recentNone}>
        <div className="fieldset" data-testid="uav-recent">
          {recent.map((f, i) => (
            <button key={f.key} type="button" className="btn sm" onClick={() => load(f.params, f.design)}>
              {f.design ?? U.recentItem(recent.length - i)} · N = {f.n_unknowns.toLocaleString(getLocale())}
            </button>
          ))}
          {!recent.length && <div className="small muted">{U.recentNone}</div>}
        </div>
      </Section>

      {job && (
        <Section id="time" title={U.time} value={sec(Object.values(job.stages).reduce((a, b) => a + b, 0))}>
          <div className="small muted" data-testid="uav-times">
            {STAGES.filter((s) => (job.stages[s] ?? 0) >= 0.005).map((s) => (
              <div key={s} className="row" style={{ justifyContent: 'space-between' }}>
                <span>{U.stageShort[s]}</span>
                <span>{sec(job.stages[s]!)}</span>
              </div>
            ))}
            {curData?.meta.timings.model_ms != null && <div style={{ marginTop: 8 }}>{U.perAngle(ms(curData.meta.timings.model_ms))}</div>}
          </div>
        </Section>
      )}
    </>
  );

  // ------------------------------------------------------------------------------------------ foot of the drawer
  const stageText = (s: UavStage) => (s === 'mesh' && job?.design ? U.stages.meshRead : U.stages[s]);
  const progress = running && job && (
    <div className="stack" style={{ gap: 6 }} data-testid="uav-progress">
      <div className="row" style={{ justifyContent: 'space-between' }}>
        <span className="small">
          {jobHere ? '' : `${U.otherDesign}: `}
          {stageText(job.stage)}
          {job.stage === 'cut' && job.cut ? ` · ${job.cut.done} / ${job.cut.total}` : ''}
        </span>
        <button type="button" className="btn sm" data-testid="uav-cancel" onClick={() => void cancel()}>
          {U.cancel}
        </button>
      </div>
      <ProgressBar fraction={job.fraction} />
    </div>
  );
  const jobError = startError ?? (jobHere && job?.state === 'failed' ? bt(job.error ?? '') : null);
  // stopped while the cut was being filled in: the curve on the screen has only some of its angles
  const partial = entry && model && jobHere && !running && !starting && asked.current === wish && job?.state !== 'done' ? { done: job?.cut?.done ?? 0, total: job?.cut?.total ?? 0 } : null;
  const canStart = !invalid && !starting && !(running && jobHere) && !entry && (!!model || !!source);
  const footer = (
    <>
      {jobError && (
        <div className="alert err" role="alert" data-testid="uav-job-error">
          {jobError}
        </div>
      )}
      {invalid && !entry && (
        <div className="alert err" role="alert" data-testid="uav-invalid">
          {invalid}
        </div>
      )}
      {jobHere && job?.state === 'cancelled' && !entry && <div className="small muted">{U.cancelled}</div>}
      {!fam.models.length && (
        <div className="small muted" data-testid="demo-no-model">
          {U.noModel}
        </div>
      )}
      {!model && !source && <div className="small muted">{U.noModelCustom}</div>}
      {progress}
      {entry && !running && (
        <div className="small muted" data-testid="uav-finished">
          {U.unknowns(entry.n_unknowns.toLocaleString(getLocale()))}
        </div>
      )}
      {partial && (
        <div className="row" style={{ justifyContent: 'space-between' }} data-testid="uav-partial">
          <span className="small muted">{partial.total ? U.cutPartial(partial.done, partial.total) : U.cancelled}</span>
          <button type="button" className="btn sm" data-testid="uav-resume" onClick={compute}>
            {U.resume}
          </button>
        </div>
      )}
      {!entry && !(running && jobHere) && (
        <button type="button" className="btn primary block" data-testid="uav-compute" disabled={!canStart} onClick={compute}>
          {model ? U.compute : U.showSolver}
        </button>
      )}
    </>
  );

  // ------------------------------------------------------------------------------------------ dock and stage
  const bar = (max: number | null, title: string, titleDb: string) =>
    max ? <Colorbar colormap={cmap} lo={db ? -range : 0} hi={db ? 0 : max} title={db ? titleDb : title} /> : null;
  const toSolved = source && solvedPhi.length > 0 && solvedPos < 0 && (
    <button type="button" className="link" data-testid="uav-to-solved" onClick={() => setPhi(nearest(solvedPhi, phi))}>
      {U.toSolved(String(Number(nearest(solvedPhi, phi).toFixed(1))))}
    </button>
  );
  const pct = (x: number | null | undefined) => (x == null || !Number.isFinite(x) ? '–' : (100 * x).toFixed(1));
  const incidence = { thetaDeg, phiDeg: phi, pol };
  const chart = cut || pin || solved?.phi_deg.length;

  const dock = diffOn ? (
    <Dock
      title={diff ? T.diffTitle(String(Number((diff.phi_deg ?? phi).toFixed(1)))) : T.diffTitleShort}
      actions={
        <>
          {cur.isFetching && <Spinner />}
          <Toggle value={diffScale} onChange={setDiffScale} options={[{ value: 'same', label: T.diffScaleSame }, { value: 'own', label: T.diffScaleOwn }]} />
          <button type="button" className="btn sm" data-testid="demo-diff-close" onClick={() => setShowDiff(false)}>
            {T.diffClose}
          </button>
        </>
      }
    >
      <div data-testid="demo-diff">
        {diff && real && bounds && camBounds && diffColors ? (
          <DemoScene
            testId="demo-diff-viewer"
            snapTitle={T.diffTitle(String(Number(phi.toFixed(1))))}
            view="iso"
            base={real}
            bounds={bounds}
            cameraBounds={{ ...camBounds, radius: (frame?.bounds ?? bounds).radius * 0.66 }}
            near
            gizmo={false}
            vertices={null}
            colors={diffColors}
            incidence={incidence}
            height={300}
            overlay={
              <>
                <div className="stage-title in-dock" data-testid="demo-diff-stats">
                  <div className="t">{T.diffRel(pct(diff.rel_l2))}</div>
                  <div className="s">{T.diffCoefRel(pct(diff.coef_rel_l2))}</div>
                </div>
                {bar(diffMax, T.diffLegend, T.diffLegendDb)}
              </>
            }
          />
        ) : (
          <div className="empty" data-testid="demo-diff-unavailable">
            {U.diffNone} {toSolved}
          </div>
        )}
      </div>
    </Dock>
  ) : (
    <Dock
      title={T.rcsShort}
      value={
        (sigma != null || sigmaRef != null) && (
          <span data-testid="demo-sigma">
            φ {deg(phi)}: {sigma != null && <b>{dbsm(sigma)}</b>}
            {sigmaRef != null && `${sigma != null ? ' · ' : ''}${U.sigmaSolver(dbsm(sigmaRef))}`}
            {sigma != null && pinSigma != null && ` · ${T.pinDelta(signed(sigma - pinSigma))}`}
          </span>
        )
      }
      actions={
        <>
          {running && job?.stage === 'cut' && <Spinner />}
          <Toggle value={chartView} onChange={setChartView} options={[{ value: 'cartesian', label: T.cartesian }, { value: 'polar', label: T.polar }]} />
          {(cut || pin) && (
            <button
              type="button"
              className="btn sm"
              data-testid="demo-pin"
              title={T.pinTitle}
              disabled={!pin && running}
              onClick={() => setPinned(pin || !cut || !model ? null : { rcs: cut, freq, pol, model })}
            >
              {pin ? T.unpin : T.pin}
            </button>
          )}
          {real && model && source && (
            <button type="button" className="btn sm" data-testid="demo-diff-open" title={T.diffOpenTitle} onClick={() => setShowDiff(true)}>
              {T.diffOpen}
            </button>
          )}
        </>
      }
    >
      {chart ? (
        <div ref={chartRef}>
          <RcsCutChart
            model={cut}
            truth={null}
            points={solved}
            pinned={pin}
            truthLabel={source ? U.solver(source) : undefined}
            phiDeg={phi}
            phiRange={[phiLo, phiHi]}
            view={chartView}
            height={chartView === 'polar' ? 300 : 230}
            onPick={(x) => setPhi(nearest(grid, Math.min(phiHi, Math.max(phiLo, x))))}
          />
        </div>
      ) : (
        <div className="empty">{model ? U.cutWait : U.solvedOnly}</div>
      )}
    </Dock>
  );

  const curErr = entry ? (errorText(cur.error) ?? errorText(mesh.error)) : null;
  const loading = shape.busy || (!!entry && (cur.isFetching || mesh.isFetching)) || starting;
  const alert = (text: ReactNode, id: string) => (
    <span className="alert err" role="alert" data-testid={id}>
      {text}
    </span>
  );
  const notes = (
    <>
      {real ? (
        <>
          φ {deg(curData!.meta.phi_deg)}
          {model && !ref && source && toSolved ? <> · {U.notSolved}, {toSolved}</> : null}
        </>
      ) : (
        <span data-testid="uav-preview-note">{U.previewNote}</span>
      )}
      {real && !model && !ref && <> · {U.notSolved} {toSolved}</>}
      {invalid && shape.error && alert(U.lastValid, 'uav-last-valid')}
      {curErr && alert(`${T.error}: ${curErr}`, 'demo-error')}
      {errorText(warm.error) && !entry && alert(errorText(warm.error), 'uav-warm-error')}
      {exportState.msg && (
        <span className={exportState.err ? 'alert err' : undefined} data-testid="demo-export-msg" style={{ display: 'block', wordBreak: 'break-all' }}>
          {exportState.msg}
        </span>
      )}
    </>
  );

  return (
    <Workspace title={T.nav} section={section} onSection={setSection} drawer={drawer} dock={dock} footer={footer}>
      {!body || !bounds || !camBounds ? (
        <div className="stage-center">{invalid ? <div className="alert err">{invalid}</div> : <Loading text={T.loadingModel} />}</div>
      ) : (
        <div ref={viewersRef} className={`views ${layout === 'three' ? 'three' : ''} ${showRef ? 'ref' : ''}`}>
          {views.map(({ v, label }, i) => (
            <DemoScene
              key={`m-${v}`}
              testId={i === 0 ? 'demo-viewer' : `demo-viewer-${v}`}
              snapTitle={withView(bodyTitle, label)}
              near
              gizmo={layout === 'single'}
              view={v}
              base={body}
              bounds={bounds}
              cameraBounds={camBounds}
              vertices={null}
              colors={colors}
              incidence={incidence}
              overlay={
                <>
                  <StageTitle
                    title={
                      <>
                        {i === 0 ? withView(bodyTitle, label) : label}
                        {i === 0 && loading && (
                          <span style={{ marginLeft: 8, verticalAlign: 'middle' }} data-testid="demo-busy">
                            <Spinner />
                          </span>
                        )}
                      </>
                    }
                  >
                    {i === 0 && notes}
                  </StageTitle>
                  {i === 0 && colors && bar(scaleMax, T.legend, T.legendDb)}
                </>
              }
            />
          ))}
          {showRef &&
            views.map(({ v, label }, i) => (
              <DemoScene
                key={`r-${v}`}
                testId={i === 0 ? 'demo-ref-viewer' : `demo-ref-viewer-${v}`}
                snapTitle={withView(solverTitle, label)}
                near
                gizmo={false}
                view={v}
                base={body}
                bounds={bounds}
                cameraBounds={camBounds}
                vertices={null}
                colors={refColors}
                incidence={incidence}
                overlay={<StageTitle title={i === 0 ? withView(solverTitle, label) : label}>{i === 0 && <>φ {deg(curData!.meta.phi_deg)}</>}</StageTitle>}
              />
            ))}
        </div>
      )}
      <StageTools view={stageView} onView={setStageView} autoMax={autoMax} exportState={exportState} onExport={(where) => void runExport(where, png)} />
    </Workspace>
  );
}
