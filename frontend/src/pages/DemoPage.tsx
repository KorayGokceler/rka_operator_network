import { Fragment, useEffect, useMemo, useRef, useState } from 'react';
import { bt, getLocale, useT } from '../i18n';
import { BRAND } from '../lib/brand';
import { ApiError } from '../api/client';
import type { Polarization } from '../api/types';
import {
  benchmarkDemo,
  useDemoBaseMesh,
  useDemoFamilies,
  useDemoMorph,
  useDemoPredict,
  useDemoValExamples,
  useDemoWarmup,
  type DemoBenchmark,
  type DemoFamily,
  type DemoPayload,
} from '../api/demo';
import { Field, Loading, Panel, Spinner, Toggle } from '../components/ui';
import { Colorbar } from '../components/Colorbar';
import { computeBounds } from '../three/meshUtils';
import { colorizeToBytes, normalizeValues } from '../lib/colormap';
import { clampParams, defaults, formatParam, frequencyOptions, randomParams, sliderStep, valFrequency } from '../lib/demo';
import { formatFrequency } from '../lib/format';
import { DemoScene } from './demo/DemoScene';
import type { ViewPreset } from '../three/Scene3D';
import { savePng } from '../api/exports';
import { loadPlotly, PLOT_COLORS } from '../charts/PlotlyChart';
import { useUi } from '../store/ui';
import { chartSize, composeSnapshot, downloadBlob, fileStem, type SnapshotPanel } from '../lib/snapshot';
import { RcsCutChart } from './demo/RcsCutChart';

/** background of the exported PNG (= --bg of the theme) */
const SNAPSHOT_BG = { dark: '#0f1215', light: '#f5f4f0' } as const;
const MORPH_DEBOUNCE_MS = 15;
const PREDICT_DEBOUNCE_MS = 120;
const RCS_DEBOUNCE_MS = 220;

function useDebounced<V>(value: V, ms: number): V {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms);
    return () => clearTimeout(t);
  }, [value, ms]);
  return v;
}

/** Shallow-stable object: a new identity only when a value changes (debounce + query keys). */
function useStableParams(p: Record<string, number>): Record<string, number> {
  const key = Object.entries(p)
    .map(([k, v]) => `${k}:${v}`)
    .join('|');
  // eslint-disable-next-line react-hooks/exhaustive-deps
  return useMemo(() => p, [key]);
}

const ms = (x: number | undefined) => (x == null ? '–' : x < 10 ? x.toFixed(1) : Math.round(x).toString());

function percentile(values: Float32Array, q: number): number {
  const s = Float32Array.from(values).sort();
  const v = s[Math.min(s.length - 1, Math.max(0, Math.round(q * (s.length - 1))))];
  return v > 0 ? v : s[s.length - 1] || 1;
}

function errorText(e: unknown): string | null {
  if (!e) return null;
  if (e instanceof ApiError && e.status === 499) return null;
  return bt(e instanceof Error ? e.message : String(e));
}

/** Only payloads that belong to the shown family / mesh are drawn (placeholder data may lag one family behind). */
function fits(p: DemoPayload | undefined, famId: string, nt: number): DemoPayload | null {
  return p && p.meta.family === famId && p.meta.n_triangles === nt ? p : null;
}

export default function DemoPage() {
  const T = useT().demo;
  const families = useDemoFamilies();
  const [famSel, setFamSel] = useState<string | null>(null);
  const list = families.data?.families ?? [];
  const fam = list.find((f) => f.id === famSel) ?? list[0] ?? null;

  if (families.isLoading) return <Loading text={T.loadingFamilies} />;
  if (families.isError)
    return (
      <div className="alert err" role="alert">
        {errorText(families.error)}
      </div>
    );
  if (!fam)
    return (
      <Panel title={T.title}>
        <div className="empty" data-testid="demo-no-families">
          {T.noFamilies}
        </div>
      </Panel>
    );
  return <DemoFamilyView key={fam.id} fam={fam} families={list} onFamily={setFamSel} device={families.data?.device ?? 'cpu'} />;
}

function DemoFamilyView(props: { fam: DemoFamily; families: DemoFamily[]; onFamily: (id: string) => void; device: string }) {
  const i18n = useT();
  const T = i18n.demo;
  const { fam } = props;
  const [modelSel, setModelSel] = useState<string | undefined>(undefined);
  const model = modelSel === undefined ? (fam.models[0]?.path ?? null) : modelSel || null;
  const [raw, setRaw] = useState<Record<string, number>>(() => defaults(fam.params));
  const params = useStableParams(clampParams(fam.params, raw));
  const [freq, setFreq] = useState<number>(fam.frequencies_hz[Math.floor((fam.frequencies_hz.length - 1) / 2)] ?? 1e9);
  const phiLo = Math.min(...fam.phi_deg);
  const phiHi = Math.max(...fam.phi_deg);
  const [phi, setPhi] = useState<number>(Math.min(phiHi, Math.max(phiLo, 30)));
  const [pol, setPol] = useState<Polarization>('theta');
  const [scaleMode, setScaleMode] = useState<'auto' | 'fixed'>('auto');
  const [fixedMax, setFixedMax] = useState<number | null>(null);
  const [db, setDb] = useState(false);
  const [range, setRange] = useState(40);
  const [compare, setCompare] = useState(false);
  const [view, setView] = useState<'polar' | 'cartesian'>('polar');
  const [layout, setLayout] = useState<'single' | 'three'>('single');
  // current-difference map |J_model - J_ref| in place of the σ cut (closing it brings the cut back)
  const [showDiff, setShowDiff] = useState(false);
  const [diffScale, setDiffScale] = useState<'same' | 'own'>('same');
  const thetaDeg = fam.theta_deg.length === 1 ? fam.theta_deg[0] : 90;

  // validation examples of the model's training data ("Doğrulama örneği aç"): fetched on the first click, then
  // previous / next; opening one sets the design's parameters and frequency and turns the comparison view on
  const [valOn, setValOn] = useState(false);
  const [valPos, setValPos] = useState(-1);
  const [valPending, setValPending] = useState<number | null>(null);
  const val = useDemoValExamples(fam.id, model, valOn);
  const valList = val.data?.examples ?? [];
  const nVal = valList.length;
  const openVal = (i: number) => {
    const ex = valList[i];
    if (!ex) return;
    setValPos(i);
    setRaw(clampParams(fam.params, ex.params));
    setFreq((f) => valFrequency(ex.frequencies_hz, fam.frequencies_hz, f));
    setCompare(true);
  };
  useEffect(() => {
    if (valPending != null && val.data) {
      setValPending(null);
      const n = val.data.examples.length;
      if (n) openVal(((valPending % n) + n) % n);
    }
  }, [valPending, val.data]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => setValPos(-1), [model]);
  const stepVal = (d: number) => {
    if (!valOn || !val.data) {
      setValOn(true);
      setValPending(d < 0 ? -1 : 0);
      return;
    }
    if (nVal) openVal((((valPos < 0 && d < 0 ? 0 : valPos) + d) % nVal + nVal) % nVal);
  };

  const [bench, setBench] = useState<{ busy: boolean; res: DemoBenchmark | null; err: string | null }>({ busy: false, res: null, err: null });
  useEffect(() => setBench({ busy: false, res: null, err: null }), [fam.id, model]);

  const base = useDemoBaseMesh(fam.id);
  const warm = useDemoWarmup(fam.id, model);
  const warmed = !warm.isLoading;

  const morphParams = useDebounced(params, MORPH_DEBOUNCE_MS);
  const predParams = useDebounced(params, PREDICT_DEBOUNCE_MS);
  const predPhi = useDebounced(phi, PREDICT_DEBOUNCE_MS);
  const rcsParams = useDebounced(params, RCS_DEBOUNCE_MS);

  const morph = useDemoMorph(fam.id, morphParams);
  const cur = useDemoPredict(
    { family: fam.id, model, params: predParams, frequency_hz: freq, phi_deg: predPhi, pol, want_rcs: false, want_vertices: false, reference: compare },
    warmed && (!!model || compare),
  );
  const rcs = useDemoPredict(
    { family: fam.id, model, params: rcsParams, frequency_hz: freq, phi_deg: phiLo, pol, want_rcs: true, want_vertices: false, reference: false },
    warmed && !!model,
  );

  const mesh = base.data ?? null;
  const nt = mesh ? mesh.triangles.length / 3 : 0;
  const bounds = useMemo(() => (mesh ? computeBounds(mesh.vertices) : null), [mesh]);
  // the camera frames 72 % of the bounding sphere: a flat aircraft then fills the wide viewport
  const camBounds = useMemo(() => (bounds ? { ...bounds, radius: bounds.radius * 0.72 } : null), [bounds]);
  const morphData = fits(morph.data, fam.id, nt);
  const curData = model ? fits(cur.data, fam.id, nt) : null;
  const refData = compare ? fits(cur.data, fam.id, nt) : null;
  const rcsData = model ? fits(rcs.data, fam.id, nt) : null;

  // robust automatic scale: the 98th percentile (edge / tip singularities would leave the rest of the body blue)
  const autoMax = useMemo(() => {
    const v = curData?.current ?? refData?.refCurrent;
    return v && v.length ? percentile(v, 0.98) : null;
  }, [curData, refData]);
  const scaleMax = scaleMode === 'fixed' && fixedMax ? fixedMax : autoMax;
  const colorize = (values: Float32Array | undefined) => {
    if (!values || values.length !== nt || !scaleMax) return null;
    return colorizeToBytes(normalizeValues(values, db ? 'db' : 'linear', 0, scaleMax, range).norm, 'jet');
  };
  const colors = useMemo(() => colorize(curData?.current), [curData, scaleMax, db, range, nt]); // eslint-disable-line react-hooks/exhaustive-deps
  const refColors = useMemo(() => colorize(refData?.refCurrent), [refData, scaleMax, db, range, nt]); // eslint-disable-line react-hooks/exhaustive-deps

  const ref = refData?.meta.reference ?? null;
  const diffOn = showDiff && !!model && compare;
  const diff = diffOn && curData ? (curData.meta.diff ?? null) : null;
  const diffValues = diff?.available && curData?.diffCurrent?.length === nt ? curData.diffCurrent : undefined;
  const diffMax = useMemo(() => {
    if (diffScale === 'same') return scaleMax;
    return diffValues && diffValues.length ? percentile(diffValues, 0.98) : null;
  }, [diffScale, diffValues, scaleMax]);
  const diffColors = useMemo(() => {
    if (!diffValues || !diffMax) return null;
    return colorizeToBytes(normalizeValues(diffValues, db ? 'db' : 'linear', 0, diffMax, range).norm, 'jet');
  }, [diffValues, diffMax, db, range]);
  const pct = (x: number | undefined) => (x == null || !Number.isFinite(x) ? '–' : (100 * x).toFixed(1));
  const allModels = [...fam.models, ...fam.other_models];
  const modelInfo = allModels.find((m) => m.path === model) ?? null;
  const busy = morph.isFetching || cur.isFetching || (!!model && warm.isFetching);
  const curErr = errorText(cur.error) ?? errorText(warm.error);
  const morphErr = errorText(morph.error) ?? errorText(base.error);

  // ---- viewers: one 3-D view, or top / bottom / side rows (model left, dataset solution right)
  const showRef = !!(compare && refData?.refVertices && ref?.current);
  const views: { v: ViewPreset; label: string }[] =
    layout === 'three'
      ? [
          { v: 'top', label: T.viewTop },
          { v: 'bottom', label: T.viewBottom },
          { v: 'side', label: T.viewSide },
        ]
      : [{ v: 'iso', label: '' }];
  const viewerH = layout === 'three' ? 300 : showRef ? 440 : 520;
  const modelTitle = model ? `${T.modelCurrent}${modelInfo ? ` · ${modelInfo.name}` : ''}` : T.modelOff;
  const refTitle = ref?.current ? `${T.truthCurrent(ref.current.phi_deg.toFixed(0))} · ${ref.design}` : '';
  const withView = (title: string, label: string) => (label ? `${label} · ${title}` : title);

  // ---- PNG export: the viewers as shown + colour bar + σ(φ) cut + caption -> Drive (backend export folder) / download
  const theme = useUi((s) => s.theme);
  const viewersRef = useRef<HTMLDivElement>(null);
  const chartRef = useRef<HTMLDivElement>(null);
  const [exportState, setExportState] = useState<{ busy: boolean; msg: string | null; err: boolean }>({ busy: false, msg: null, err: false });
  const makePng = async (): Promise<{ blob: Blob; stem: string }> => {
    const panels: SnapshotPanel[] = [];
    viewersRef.current?.querySelectorAll<HTMLElement>('[data-snap-title]').forEach((el) => {
      const canvas = el.querySelector<HTMLCanvasElement>('.viewport canvas');
      if (canvas) panels.push({ canvas, title: el.dataset.snapTitle ?? '' });
    });
    if (!panels.length) throw new Error(i18n.errors.noViewer);
    const canvases = panels.map((p) => p.canvas);
    const columns = showRef ? 2 : 1;
    const scale = canvases[0].width / Math.max(1, canvases[0].clientWidth);
    const c = PLOT_COLORS[theme];
    let chart: { url: string; title: string } | null = null;
    const gd = chartRef.current?.querySelector<HTMLElement>('.plot-host');
    if (gd && gd.querySelector('.plotly')) {
      const P = await loadPlotly();
      const sz = chartSize(panels, columns, scale);
      chart = { url: await P.toImage(gd, { format: 'png', width: sz.width, height: sz.height, scale }), title: T.rcsTitle(thetaDeg.toFixed(0)) };
    }
    const polText = pol === 'theta' ? T.polTheta : T.polPhi;
    const caption = [
      `${T.captionModel}: ${modelInfo?.name ?? T.captionNone} · ${T.frequency} ${formatFrequency(freq)} · ${T.polarization} ${polText} · ` +
        `φ = ${phi.toFixed(0)}° (θ = ${thetaDeg.toFixed(0)}°) · ${fam.id}`,
      fam.params.map((p) => `${T.paramLabels[p.name] ?? p.name} ${formatParam(params[p.name], p.unit)}`).join(' · '),
      `${BRAND.company} · ${new Date().toLocaleString(getLocale())}`,
    ];
    const blob = await composeSnapshot(
      {
        panels,
        columns,
        colorbar: scaleMax && colors ? { colormap: 'jet', lo: db ? -range : 0, hi: db ? 0 : scaleMax, title: db ? T.legendDb : T.legend } : null,
        chart,
        caption,
        colors: { bg: SNAPSHOT_BG[theme], panel: c.paper, text: c.text, dim: c.dim },
      },
      scale,
    );
    const now = new Date();
    const stamp = `${now.getFullYear()}${String(now.getMonth() + 1).padStart(2, '0')}${String(now.getDate()).padStart(2, '0')}-` +
      `${String(now.getHours()).padStart(2, '0')}${String(now.getMinutes()).padStart(2, '0')}${String(now.getSeconds()).padStart(2, '0')}`;
    const stem = fileStem(['demo', layout === 'three' ? '3view' : null, modelInfo?.name, ref?.design, `${(freq / 1e9).toFixed(2)}GHz`, `phi${phi.toFixed(0)}`, pol, stamp]);
    return { blob, stem };
  };
  const exportPng = async (where: 'drive' | 'download') => {
    setExportState({ busy: true, msg: T.exporting, err: false });
    try {
      const { blob, stem } = await makePng();
      if (where === 'download') {
        downloadBlob(blob, `${stem}.png`);
        setExportState({ busy: false, msg: null, err: false });
      } else {
        const r = await savePng(blob, stem);
        setExportState({ busy: false, msg: T.exported(r.path), err: false });
      }
    } catch (e) {
      setExportState({ busy: false, msg: `${T.exportError}: ${errorText(e)}`, err: true });
    }
  };

  const legend = scaleMax ? (
    <Colorbar colormap="jet" lo={db ? -range : 0} hi={db ? 0 : scaleMax} title={db ? T.legendDb : T.legend} height={160} />
  ) : null;

  const latency = (
    <div className="overlay-card mono" data-testid="demo-latency" style={{ minWidth: 150, maxWidth: showRef ? 'min(260px, 40vw)' : 'min(420px, 40vw)' }}>
      {curData ? (
        <div
          style={{ fontSize: 15, fontWeight: 600 }}
          data-testid="demo-latency-predict"
          data-stamp={`${curData.meta.phi_deg}|${curData.meta.pol}|${curData.meta.frequency_hz}|${Object.values(curData.meta.params).join(',')}`}
        >
          {T.latency(ms(curData.clientMs))}
        </div>
      ) : null}
      {curData?.meta.timings.gpu_ms != null && (
        <div style={{ fontSize: 13, fontWeight: 600 }} data-testid="demo-latency-gpu">
          {T.gpuLatency(ms(curData.meta.timings.gpu_ms))}
        </div>
      )}
      {curData?.meta.timings.solve_ms != null && (
        <div className="small" data-testid="demo-latency-solve">
          {T.solveLatency(ms(curData.meta.timings.solve_ms), curData.meta.timings.n_exc ?? 1)}
        </div>
      )}
      {curData && (
        <div className="small muted">
          {T.server} {ms(curData.meta.timings.total_ms)} ms{curData.meta.timings.encode_cached ? ` · ${T.cached}` : ''}
          {curData.meta.model?.device ? ` · ${curData.meta.model.device.toUpperCase()}` : ''}
        </div>
      )}
      {morphData && <div className="small muted">{T.morphLatency(ms(morphData.clientMs))}</div>}
      {rcsData && (
        <div className="small muted">
          {T.rcsLatency(ms(rcsData.clientMs))}
          {rcsData.meta.timings.gpu_ms != null ? ` · ${T.gpuShort} ${ms(rcsData.meta.timings.gpu_ms)} ms` : ''}
          {rcsData.meta.timings.encode_cached ? ` · ${T.cached}` : ''}
        </div>
      )}
    </div>
  );

  const set = (name: string, v: number) => setRaw((r) => ({ ...clampParams(fam.params, r), [name]: v }));

  return (
    <div className="stack" style={{ gap: 14 }}>
      <div className="grid-results" style={{ gridTemplateColumns: '330px minmax(0, 1fr)' }}>
        <div className="stack" style={{ gap: 14 }}>
          <Panel title={T.title}>
            <div className="stack" style={{ gap: 12 }}>
              <p className="small muted" style={{ margin: 0 }}>
                {T.intro}
              </p>
              {props.families.length > 1 && (
                <Field label={T.family}>
                  <select aria-label={T.family} value={fam.id} onChange={(e) => props.onFamily(e.target.value)}>
                    {props.families.map((f) => (
                      <option key={f.id} value={f.id}>
                        {bt(f.name)} — {f.n_designs} {T.designs}, N={f.n_unknowns}
                      </option>
                    ))}
                  </select>
                </Field>
              )}
              {props.families.length <= 1 && (
                <div className="small faint" data-testid="demo-family">
                  {T.family}: <span className="mono">{bt(fam.name)}</span> · {fam.n_designs} {T.designs} · N = {fam.n_unknowns}
                </div>
              )}
              <Field label={T.model}>
                <select aria-label={T.model} data-testid="demo-model" value={model ?? ''} onChange={(e) => setModelSel(e.target.value)}>
                  <option value="">{T.noModelOption}</option>
                  {fam.models.map((m) => (
                    <option key={m.path} value={m.path}>
                      {m.name} ({m.match ? T.match[m.match] : ''}
                      {m.val_loss != null ? ` · val ${m.val_loss.toPrecision(2)}` : ''})
                    </option>
                  ))}
                  {fam.other_models.length > 0 && (
                    <optgroup label={T.otherModels}>
                      {fam.other_models.map((m) => (
                        <option key={m.path} value={m.path}>
                          {m.name}
                        </option>
                      ))}
                    </optgroup>
                  )}
                </select>
              </Field>
              <div className="row wrap" style={{ gap: 10, alignItems: 'flex-end' }}>
                <Field label={T.frequency}>
                  <select aria-label={T.frequency} data-testid="demo-freq" value={freq} onChange={(e) => setFreq(Number(e.target.value))}>
                    {frequencyOptions(fam.frequencies_hz, freq).map((f) => (
                      <option key={f} value={f}>
                        {formatFrequency(f)}
                      </option>
                    ))}
                  </select>
                </Field>
                <Field group label={T.polarization}>
                  <Toggle value={pol} onChange={setPol} options={[{ value: 'theta', label: T.polTheta }, { value: 'phi', label: T.polPhi }]} />
                </Field>
              </div>
              <Field label={`${T.incidence}: ${phi.toFixed(0)}°  (θ = ${thetaDeg.toFixed(0)}°)`}>
                <input
                  type="range"
                  aria-label={T.incidence}
                  data-testid="demo-phi"
                  min={phiLo}
                  max={phiHi}
                  step={1}
                  value={phi}
                  onChange={(e) => setPhi(Number(e.target.value))}
                />
              </Field>
              <div className="stack" style={{ gap: 6 }} data-testid="demo-val">
                <div className="row wrap" style={{ gap: 6, alignItems: 'center' }}>
                  <button className="btn sm" data-testid="demo-val-open" title={T.valTitle} onClick={() => stepVal(1)}>
                    {T.valOpen}
                  </button>
                  {valPos >= 0 && nVal > 0 && (
                    <>
                      <button className="btn sm" data-testid="demo-val-prev" onClick={() => stepVal(-1)}>
                        {T.valPrev}
                      </button>
                      <button className="btn sm" data-testid="demo-val-next" onClick={() => stepVal(1)}>
                        {T.valNext}
                      </button>
                    </>
                  )}
                  {valOn && val.isFetching && <Spinner />}
                </div>
                {valPos >= 0 && valList[valPos] && (
                  <div className="small mono" data-testid="demo-val-index">
                    {T.valIndex(valPos + 1, nVal)} · {valList[valPos].design}
                  </div>
                )}
                {valOn && val.isLoading && <div className="small muted">{T.valLoading}</div>}
                {valOn && val.data && nVal === 0 && (
                  <div className="small muted" data-testid="demo-val-none">
                    {T.valNone}
                  </div>
                )}
                {valOn && val.data?.source === 'family' && nVal > 0 && <div className="small faint">{T.valFamilySource}</div>}
                {valOn && errorText(val.error) && <div className="small" style={{ color: 'var(--err)' }}>{errorText(val.error)}</div>}
              </div>
            </div>
          </Panel>

          {model && (
            <Panel title={T.bench}>
              <div className="stack" style={{ gap: 8 }}>
                <div className="small muted">{T.benchHint}</div>
                <div>
                  <button
                    className="btn sm"
                    data-testid="demo-bench"
                    disabled={bench.busy}
                    onClick={async () => {
                      setBench({ busy: true, res: null, err: null });
                      try {
                        const res = await benchmarkDemo({ family: fam.id, model, params: predParams, frequency_hz: freq, repeats: 3 });
                        setBench({ busy: false, res, err: null });
                      } catch (e) {
                        setBench({ busy: false, res: null, err: errorText(e) });
                      }
                    }}
                  >
                    {bench.busy ? T.benchRunning : T.benchRun}
                  </button>
                </div>
                {bench.err && <div className="small" style={{ color: 'var(--err)' }}>{bt(bench.err)}</div>}
                {bench.res && (
                  <div className="small mono" data-testid="demo-bench-result">
                    <div className="muted">
                      {T.benchDevice(bt(bench.res.device_name), bench.res.n_rwg, bench.res.n_exc)} · {T.benchMedian(bench.res.repeats)}
                    </div>
                    <div style={{ fontWeight: 600 }}>
                      {T.benchSolve}: {ms(bench.res.median.solve_ms)} ms
                    </div>
                    <div>
                      {T.benchFeatures}: {ms(bench.res.median.features_ms)} ms
                    </div>
                    <div>
                      {T.benchEncode}: {ms(bench.res.median.encode_ms)} ms
                    </div>
                    <div>
                      {T.benchHead}: {ms(bench.res.median.head_ms)} ms
                    </div>
                    {bench.res.median.gpu_ms != null && (
                      <div>
                        {T.benchGpu}: {ms(bench.res.median.gpu_ms)} ms
                      </div>
                    )}
                    <div>
                      {T.benchPerExc}: {ms(bench.res.per_exc_ms)} ms
                    </div>
                  </div>
                )}
              </div>
            </Panel>
          )}

          <Panel
            title={T.params}
            actions={
              <div className="row" style={{ gap: 6 }}>
                <button className="btn sm" data-testid="demo-reset" onClick={() => setRaw(defaults(fam.params))}>
                  {T.reset}
                </button>
                <button className="btn sm" data-testid="demo-random" onClick={() => setRaw(randomParams(fam.params))}>
                  {T.random}
                </button>
              </div>
            }
          >
            <div className="stack" style={{ gap: 10 }}>
              {fam.params.map((p) => (
                <Field
                  key={p.name}
                  label={
                    <span className="row" style={{ justifyContent: 'space-between', width: '100%' }}>
                      <span>{T.paramLabels[p.name] ?? p.name}</span>
                      <span className="mono">{formatParam(params[p.name], p.unit)}</span>
                    </span>
                  }
                >
                  <input
                    type="range"
                    aria-label={T.paramLabels[p.name] ?? p.name}
                    data-testid={`demo-param-${p.name}`}
                    min={p.lo}
                    max={p.hi}
                    step={sliderStep(p)}
                    value={params[p.name]}
                    onChange={(e) => set(p.name, Number(e.target.value))}
                    title={bt(p.description)}
                  />
                </Field>
              ))}
            </div>
          </Panel>

          <Panel title={T.display}>
            <div className="stack" style={{ gap: 12 }}>
              <Field group label={T.layout}>
                <Toggle
                  value={layout}
                  onChange={setLayout}
                  options={[
                    { value: 'single', label: T.layoutSingle },
                    { value: 'three', label: T.layoutThree },
                  ]}
                />
              </Field>
              <Field group label={T.colorScale}>
                <Toggle
                  value={scaleMode}
                  onChange={(v) => {
                    setScaleMode(v);
                    if (v === 'fixed') setFixedMax(autoMax);
                  }}
                  options={[
                    { value: 'auto', label: T.scaleAuto },
                    { value: 'fixed', label: T.scaleFixed },
                  ]}
                />
              </Field>
              <Field group label="|J|">
                <Toggle
                  value={db ? 'db' : 'linear'}
                  onChange={(v) => setDb(v === 'db')}
                  options={[
                    { value: 'linear', label: T.linear },
                    { value: 'db', label: T.db },
                  ]}
                />
              </Field>
              {db && (
                <Field label={`${T.range}: ${range} dB`}>
                  <input type="range" min={10} max={60} step={5} value={range} onChange={(e) => setRange(Number(e.target.value))} aria-label={T.range} />
                </Field>
              )}
              <label className="row" style={{ gap: 8, cursor: 'pointer' }}>
                <input type="checkbox" data-testid="demo-compare" checked={compare} onChange={(e) => setCompare(e.target.checked)} />
                <span>{T.compare}</span>
              </label>
              {ref && (
                <div className="small" data-testid="demo-nearest">
                  <div>
                    {T.nearest}: <span className="mono">{ref.design}</span> [{ref.split}] · {T.distance} {ref.distance.toFixed(3)}
                  </div>
                  <button className="btn sm" style={{ marginTop: 6 }} data-testid="demo-goto" onClick={() => setRaw(clampParams(fam.params, ref.params))}>
                    {T.goToDesign}
                  </button>
                </div>
              )}
            </div>
          </Panel>
        </div>

        <div className="stack" style={{ gap: 12 }}>
          {!model && <div className="alert" role="status" data-testid="demo-no-model">{fam.models.length ? T.modelOff : T.noModel}</div>}
          {curErr && model && (
            <div className="alert err" role="alert" data-testid="demo-error">
              {T.error}: {curErr}
            </div>
          )}
          {morphErr && (
            <div className="alert err" role="alert">
              {T.geomError}: {morphErr}
            </div>
          )}
          {mesh && bounds && (
            <div className="row" style={{ gap: 8, flexWrap: 'wrap' }}>
              <button className="btn sm primary" data-testid="demo-export-drive" disabled={exportState.busy} title={T.exportDriveTitle} onClick={() => void exportPng('drive')}>
                {T.exportDrive}
              </button>
              <button className="btn sm" data-testid="demo-export-download" disabled={exportState.busy} onClick={() => void exportPng('download')}>
                {T.exportDownload}
              </button>
              {exportState.busy && <Spinner />}
              {exportState.msg && (
                <span className={`small mono ${exportState.err ? '' : 'muted'}`} data-testid="demo-export-msg" style={{ wordBreak: 'break-all', color: exportState.err ? 'var(--err)' : undefined }}>
                  {exportState.msg}
                </span>
              )}
            </div>
          )}
          {!mesh || !bounds ? (
            <Panel>
              <Loading text={T.loadingModel} />
            </Panel>
          ) : (
            <div ref={viewersRef} style={{ display: 'grid', gap: 12, gridTemplateColumns: showRef ? 'minmax(0,1fr) minmax(0,1fr)' : 'minmax(0,1fr)' }}>
              {views.map(({ v, label }, row) => (
                <Fragment key={v}>
                  <DemoScene
                    testId={row === 0 ? 'demo-viewer' : `demo-viewer-${v}`}
                    snapTitle={withView(modelTitle, label)}
                    view={v}
                    base={mesh}
                    bounds={bounds}
                    cameraBounds={camBounds ?? bounds}
                    vertices={morphData?.vertices ?? null}
                    colors={colors}
                    incidence={{ thetaDeg, phiDeg: phi, pol }}
                    height={viewerH}
                    overlay={
                      <>
                        <div className="overlay-tl">
                          <div className="overlay-card small">
                            {withView(modelTitle, label)}
                            {row === 0 && busy && (
                              <span style={{ marginLeft: 8, verticalAlign: 'middle' }} data-testid="demo-busy">
                                <Spinner />
                              </span>
                            )}
                          </div>
                        </div>
                        {row === 0 && <div className="overlay-tr">{latency}</div>}
                        {row === 0 && model && warm.isLoading && (
                          <div className="overlay-tl" style={{ top: '45%', left: '35%' }}>
                            <Loading text={T.loadingModel} />
                          </div>
                        )}
                        {row === 0 && legend && <div className="overlay-bl">{legend}</div>}
                      </>
                    }
                  />
                  {showRef && ref?.current && refData?.refVertices && (
                    <DemoScene
                      testId={row === 0 ? 'demo-ref-viewer' : `demo-ref-viewer-${v}`}
                      snapTitle={withView(refTitle, label)}
                      view={v}
                      base={mesh}
                      bounds={bounds}
                      cameraBounds={camBounds ?? bounds}
                      vertices={refData.refVertices}
                      colors={refColors}
                      incidence={{ thetaDeg: ref.current.theta_deg, phiDeg: ref.current.phi_deg, pol }}
                      height={viewerH}
                      overlay={
                        <>
                          <div className="overlay-tl">
                            <div className="overlay-card small">
                              {label ? `${label} · ` : ''}
                              {T.truthCurrent(ref.current.phi_deg.toFixed(0))} · <span className="mono">{ref.design}</span>
                            </div>
                          </div>
                          {row === 0 && Math.abs(ref.current.phi_deg - phi) > 0.5 && (
                            <div className="overlay-br">
                              <button className="btn sm interactive" onClick={() => setPhi(ref.current!.phi_deg)}>
                                {T.setPhi(ref.current.phi_deg.toFixed(0))}
                              </button>
                            </div>
                          )}
                        </>
                      }
                    />
                  )}
                </Fragment>
              ))}
            </div>
          )}
          {compare && ref && !ref.current && <div className="small muted">{T.noTruthCurrent}</div>}

          {diffOn ? (
            <Panel
              title={diff?.available && diff.phi_deg != null ? T.diffTitle(diff.phi_deg.toFixed(0)) : T.diffTitleShort}
              actions={
                <div className="row" style={{ gap: 8 }}>
                  {cur.isFetching && <Spinner />}
                  <Field group label={T.diffScale}>
                    <Toggle
                      value={diffScale}
                      onChange={setDiffScale}
                      options={[
                        { value: 'same', label: T.diffScaleSame },
                        { value: 'own', label: T.diffScaleOwn },
                      ]}
                    />
                  </Field>
                  <button className="btn sm" data-testid="demo-diff-close" onClick={() => setShowDiff(false)}>
                    {T.diffClose}
                  </button>
                </div>
              }
            >
              <div data-testid="demo-diff">
                {diff?.available && diffValues && refData?.refVertices && ref?.current && bounds && mesh ? (
                  <DemoScene
                    testId="demo-diff-viewer"
                    snapTitle={T.diffTitle((diff.phi_deg ?? phi).toFixed(0))}
                    view="iso"
                    base={mesh}
                    bounds={bounds}
                    cameraBounds={camBounds ?? bounds}
                    vertices={refData.refVertices}
                    colors={diffColors}
                    incidence={{ thetaDeg: ref.current.theta_deg, phiDeg: ref.current.phi_deg, pol }}
                    height={360}
                    overlay={
                      <>
                        <div className="overlay-tl">
                          <div className="overlay-card small mono" data-testid="demo-diff-stats">
                            <div style={{ fontWeight: 600 }}>{T.diffRel(pct(diff.rel_l2))}</div>
                            <div className="muted">{T.diffCoefRel(pct(diff.coef_rel_l2))}</div>
                            <div className="faint">{ref.design}</div>
                          </div>
                        </div>
                        {diffMax ? (
                          <div className="overlay-bl">
                            <Colorbar colormap="jet" lo={db ? -range : 0} hi={db ? 0 : diffMax} title={db ? T.diffLegendDb : T.diffLegend} height={140} />
                          </div>
                        ) : null}
                      </>
                    }
                  />
                ) : diff && !diff.available ? (
                  <div className="stack" style={{ gap: 8 }} data-testid="demo-diff-unavailable">
                    <div className="small muted">{T.diffReason[diff.reason ?? 'no_reference']}</div>
                    <div className="row wrap" style={{ gap: 6 }}>
                      {diff.reason === 'geometry' && ref && (
                        <button className="btn sm" onClick={() => setRaw(clampParams(fam.params, ref.params))}>
                          {T.goToDesign}
                        </button>
                      )}
                      {diff.reason === 'phi' && ref?.current && (
                        <button className="btn sm" onClick={() => setPhi(ref.current!.phi_deg)}>
                          {T.setPhi(ref.current.phi_deg.toFixed(0))}
                        </button>
                      )}
                      {diff.reason === 'frequency' && ref && (
                        <button className="btn sm" onClick={() => setFreq(ref.frequency_hz)}>
                          {T.diffSetFreq(formatFrequency(ref.frequency_hz))}
                        </button>
                      )}
                    </div>
                  </div>
                ) : (
                  <div className="empty">{T.diffLoading}</div>
                )}
              </div>
            </Panel>
          ) : (
            <Panel
              title={T.rcsTitle(thetaDeg.toFixed(0))}
              actions={
                <div className="row" style={{ gap: 8 }}>
                  {model && rcs.isFetching && (
                    <span className="small muted row" style={{ gap: 6 }}>
                      <Spinner /> {T.rcsWaiting}
                    </span>
                  )}
                  <Toggle value={view} onChange={setView} options={[{ value: 'polar', label: T.polar }, { value: 'cartesian', label: T.cartesian }]} />
                  {model && (
                    <button
                      className="btn sm"
                      data-testid="demo-diff-open"
                      title={T.diffOpenTitle}
                      onClick={() => {
                        setShowDiff(true);
                        setCompare(true);
                      }}
                    >
                      {T.diffOpen}
                    </button>
                  )}
                </div>
              }
            >
              {model || ref?.rcs ? (
                <div ref={chartRef}>
                <RcsCutChart
                  model={rcsData?.meta.rcs ?? null}
                  truth={ref?.rcs ?? null}
                  truthLabel={ref ? T.rcsTruth(ref.design) : undefined}
                  phiDeg={phi}
                  view={view}
                  height={300}
                />
                </div>
              ) : (
                <div className="empty">{T.rcsNone}</div>
              )}
              {model && errorText(rcs.error) && <div className="alert err">{errorText(rcs.error)}</div>}
            </Panel>
          )}
        </div>
      </div>
      <div className="small faint">
        {T.device}: {props.device.toUpperCase()}
      </div>
    </div>
  );
}
