import { useEffect, useMemo, useRef, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { bt, getLocale, useT } from '../i18n';
import { BRAND } from '../lib/brand';
import { ApiError } from '../api/client';
import type { Polarization } from '../api/types';
import {
  benchmarkDemo,
  paramsKey,
  useDemoBaseMesh,
  useDemoConfidence,
  useDemoConfidenceStatus,
  useDemoFamilies,
  useDemoMorph,
  useDemoPredict,
  useDemoValExamples,
  useDemoWarmup,
  type DemoBenchmark,
  type DemoFamily,
  type DemoPayload,
  type DemoRcsCut,
} from '../api/demo';
import { Field, Loading, Spinner, Toggle } from '../components/ui';
import { Colorbar } from '../components/Colorbar';
import { ColormapField } from '../components/ColormapField';
import { Dock, Menu, Section, StageTitle, Workspace } from '../components/Shell';
import { computeBounds } from '../three/meshUtils';
import { colorizeToBytes, normalizeValues } from '../lib/colormap';
import { clampParams, defaults, formatParam, frequencyOptions, interpAt, randomParams, sliderStep, valFrequency } from '../lib/demo';
import { formatFrequency } from '../lib/format';
import { DemoScene } from './demo/DemoScene';
import type { ViewPreset } from '../three/Scene3D';
import { savePng } from '../api/exports';
import { loadPlotly, PLOT_COLORS } from '../charts/PlotlyChart';
import { usePrefs, useUi } from '../store/ui';
import { SCENE } from '../three/palette';
import { chartSize, composeSnapshot, downloadBlob, fileStem, type SnapshotPanel } from '../lib/snapshot';
import { RcsCutChart } from './demo/RcsCutChart';
import { ConfidenceBadge, ConfidenceSection } from './demo/ConfidenceSection';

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
  if (families.isError || !fam)
    return (
      <div className="page">
        <div className="page-title">
          <h1>{T.title}</h1>
        </div>
        {families.isError ? (
          <div className="alert err" role="alert">
            {errorText(families.error)}
          </div>
        ) : (
          <div className="empty" data-testid="demo-no-families">
            {T.noFamilies}
          </div>
        )}
      </div>
    );
  return <DemoFamilyView key={fam.id} fam={fam} families={list} onFamily={setFamSel} device={families.data?.device ?? 'cpu'} />;
}

function DemoFamilyView(props: { fam: DemoFamily; families: DemoFamily[]; onFamily: (id: string) => void; device: string }) {
  const i18n = useT();
  const T = i18n.demo;
  const { fam } = props;
  const cmap = usePrefs((s) => s.colormap);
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
  const [view, setView] = useState<'polar' | 'cartesian'>('cartesian');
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

  // the σ cut of an earlier shape, kept as the grey curve the current one is measured against
  const [pinned, setPinned] = useState<{ rcs: DemoRcsCut; freq: number; pol: Polarization; model: string } | null>(null);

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

  // calibrated confidence: asked after the σ cut (it needs further model runs), shown only for the cut it belongs to
  const qc = useQueryClient();
  const [tolDb, setTolDb] = useState(3);
  const [showBand, setShowBand] = useState(true);
  const confStatus = useDemoConfidenceStatus(fam.id, model, warmed);
  const confJob = confStatus.data?.job?.status;
  const confWas = useRef(confJob);
  useEffect(() => {
    if (confWas.current === 'running' && confJob === 'done') void qc.invalidateQueries({ queryKey: ['demo', 'confidence'] });
    confWas.current = confJob;
  }, [confJob, qc]);
  const confQuery = useDemoConfidence(
    model ? { family: fam.id, model, params: rcsParams, frequency_hz: freq, phi_deg: predPhi, pol } : null,
    confStatus.data?.status === 'ok' && rcs.isSuccess && !rcs.isPlaceholderData,
  );

  const mesh = base.data ?? null;
  const nt = mesh ? mesh.triangles.length / 3 : 0;
  const bounds = useMemo(() => (mesh ? computeBounds(mesh.vertices) : null), [mesh]);
  // the camera frames a part of the bounding sphere: a flat aircraft then fills the wide viewport
  const camBounds = useMemo(() => (bounds ? { ...bounds, radius: bounds.radius * (layout === 'three' ? 1.02 : compare ? 1 : 0.62) } : null), [bounds, layout, compare]);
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
    return colorizeToBytes(normalizeValues(values, db ? 'db' : 'linear', 0, scaleMax, range).norm, cmap);
  };
  const colors = useMemo(() => colorize(curData?.current), [curData, scaleMax, db, range, nt, cmap]); // eslint-disable-line react-hooks/exhaustive-deps
  const refColors = useMemo(() => colorize(refData?.refCurrent), [refData, scaleMax, db, range, nt, cmap]); // eslint-disable-line react-hooks/exhaustive-deps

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
    return colorizeToBytes(normalizeValues(diffValues, db ? 'db' : 'linear', 0, diffMax, range).norm, cmap);
  }, [diffValues, diffMax, db, range, cmap]);
  const pct = (x: number | undefined) => (x == null || !Number.isFinite(x) ? '–' : (100 * x).toFixed(1));
  const allModels = [...fam.models, ...fam.other_models];
  const modelInfo = allModels.find((m) => m.path === model) ?? null;
  const busy = morph.isFetching || cur.isFetching || (!!model && warm.isFetching);
  const curErr = errorText(cur.error) ?? errorText(warm.error);
  const morphErr = errorText(morph.error) ?? errorText(base.error);

  // ---- viewers: one 3-D view, or top / bottom / side in a row (dataset solution beside it / in a second row)
  const showRef = !!(compare && refData?.refVertices && ref?.current);
  const views: { v: ViewPreset; label: string }[] =
    layout === 'three'
      ? [
          { v: 'top', label: T.viewTop },
          { v: 'bottom', label: T.viewBottom },
          { v: 'side', label: T.viewSide },
        ]
      : [{ v: 'iso', label: '' }];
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
    const columns = layout === 'three' ? 3 : showRef ? 2 : 1;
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
        colorbar: scaleMax && colors ? { colormap: cmap, lo: db ? -range : 0, hi: db ? 0 : scaleMax, title: db ? T.legendDb : T.legend } : null,
        chart,
        caption,
        colors: { bg: SCENE[theme].bg, panel: c.paper, text: c.text, dim: c.dim },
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

  const cut = rcsData?.meta.rcs ?? null;
  const cd = confQuery.data;
  const cm = rcsData?.meta;
  const conf =
    cut && cd && cm && confStatus.data?.status === 'ok' && cd.model === model && cd.family === fam.id && cd.frequency_hz === cm.frequency_hz && cd.pol === cm.pol && paramsKey(cd.params) === paramsKey(cm.params)
      ? cd.confidence
      : null;
  const bandAt = conf ? interpAt(conf.phi_deg, conf.band_db, phi) : null;
  const pin = pinned && pinned.freq === freq && pinned.pol === pol && pinned.model === model ? pinned.rcs : null;
  const sigma = cut ? interpAt(cut.phi_deg, cut.co_dbsm, phi) : null;
  const pinSigma = pin ? interpAt(pin.phi_deg, pin.co_dbsm, phi) : null;
  const signed = (x: number) => `${x > 0 ? '+' : x < 0 ? '−' : ''}${Math.abs(x).toFixed(1)}`;

  const set = (name: string, v: number) => setRaw((r) => ({ ...clampParams(fam.params, r), [name]: v }));
  const changed = fam.params.some((p) => Math.abs(params[p.name] - p.default) > 1e-9);
  const polLabel = pol === 'theta' ? 'θ' : 'φ';
  const timing = curData?.meta.timings;

  const runBench = async () => {
    if (!model) return;
    setBench({ busy: true, res: null, err: null });
    try {
      const res = await benchmarkDemo({ family: fam.id, model, params: predParams, frequency_hz: freq, repeats: 3 });
      setBench({ busy: false, res, err: null });
    } catch (e) {
      setBench({ busy: false, res: null, err: errorText(e) });
    }
  };

  const band = useMemo(
    () => (conf && showBand ? { db: conf.band_db, label: T.confBandLegend(Math.round(100 * conf.band_level)) } : null),
    [conf, showBand, T],
  );

  const drawer = (
    <>
      <Section id="design" title={T.design} value={modelInfo?.name ?? T.modelNone}>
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
          <div className="small faint">
            {T.device}: {props.device.toUpperCase()}
          </div>
        </div>
      </Section>

      <Section id="wave" title={T.wave} value={`${formatFrequency(freq)} · φ ${phi.toFixed(0)}° · ${polLabel} pol.`}>
        <div className="fieldset">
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
          <Field label={`${T.incidence}: ${phi.toFixed(0)}°`}>
            <input
              type="range"
              className="accent"
              aria-label={T.incidence}
              data-testid="demo-phi"
              min={phiLo}
              max={phiHi}
              step={1}
              value={phi}
              onChange={(e) => setPhi(Number(e.target.value))}
            />
          </Field>
        </div>
      </Section>

      <Section id="shape" title={T.shape} value={changed ? T.shapeChanged : T.shapeDefault}>
        <div className="fieldset">
          {fam.params.map((p) => (
            <label className="param" key={p.name}>
              <span>{T.paramLabels[p.name] ?? p.name}</span>
              <span className="v">{formatParam(params[p.name], p.unit)}</span>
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
            </label>
          ))}
          <div className="row">
            <button type="button" className="btn sm" data-testid="demo-reset" onClick={() => setRaw(defaults(fam.params))}>
              {T.reset}
            </button>
            <button type="button" className="btn sm" data-testid="demo-random" onClick={() => setRaw(randomParams(fam.params))}>
              {T.random}
            </button>
          </div>
        </div>
      </Section>

      <Section id="compare" title={T.compareTitle} value={compare ? (ref?.design ?? i18n.shell.on) : i18n.shell.off}>
        <div className="fieldset">
          <label className="check">
            <input type="checkbox" data-testid="demo-compare" checked={compare} onChange={(e) => setCompare(e.target.checked)} />
            <span>{T.compare}</span>
          </label>
          {ref && (
            <div className="small muted" data-testid="demo-nearest">
              {ref.design} [{ref.split}] · {T.distance} {ref.distance.toFixed(3)}
              {ref.distance > 1e-6 && (
                <div style={{ marginTop: 8 }}>
                  <button type="button" className="btn sm" data-testid="demo-goto" onClick={() => setRaw(clampParams(fam.params, ref.params))}>
                    {T.goToDesign}
                  </button>
                </div>
              )}
            </div>
          )}
          {compare && ref && !ref.current && <div className="small muted">{T.noTruthCurrent}</div>}
          <div className="stack" style={{ gap: 8 }} data-testid="demo-val">
            <div className="row wrap">
              <button type="button" className="btn sm" data-testid="demo-val-open" title={T.valTitle} onClick={() => stepVal(1)}>
                {T.valOpen}
              </button>
              {valOn && val.isFetching && <Spinner />}
            </div>
            {valPos >= 0 && valList[valPos] && (
              <div className="small" data-testid="demo-val-index">
                {T.valIndex(valPos + 1, nVal)} · {valList[valPos].design}
              </div>
            )}
            {valPos >= 0 && nVal > 0 && (
              <div className="row">
                <button type="button" className="btn sm" data-testid="demo-val-prev" onClick={() => stepVal(-1)}>
                  {T.valPrev}
                </button>
                <button type="button" className="btn sm" data-testid="demo-val-next" onClick={() => stepVal(1)}>
                  {T.valNext}
                </button>
              </div>
            )}
            {valOn && val.isLoading && <div className="small muted">{T.valLoading}</div>}
            {valOn && val.data && nVal === 0 && (
              <div className="small muted" data-testid="demo-val-none">
                {T.valNone}
              </div>
            )}
            {valOn && val.data?.source === 'family' && nVal > 0 && <div className="small faint">{T.valFamilySource}</div>}
            {valOn && errorText(val.error) && <div className="alert err">{errorText(val.error)}</div>}
          </div>
        </div>
      </Section>

      {model && (
        <ConfidenceSection
          family={fam.id}
          model={model}
          status={confStatus.data ?? null}
          statusError={errorText(confStatus.error)}
          confidence={conf}
          busy={confQuery.isFetching}
          error={errorText(confQuery.error)}
          phiDeg={phi}
          tolDb={tolDb}
          onTol={setTolDb}
          band={showBand}
          onBand={setShowBand}
        />
      )}

      {model && (
        <Section id="time" title={T.time} value={curData ? `${ms(curData.clientMs)} ms` : undefined}>
          <div className="fieldset">
            {timing && (
              <div className="small muted" data-testid="demo-latency">
                {timing.gpu_ms != null && <div data-testid="demo-latency-gpu">{T.gpuLatency(ms(timing.gpu_ms))}</div>}
                {timing.solve_ms != null && <div data-testid="demo-latency-solve">{T.solveLatency(ms(timing.solve_ms), timing.n_exc ?? 1)}</div>}
                <div>
                  {T.server} {ms(timing.total_ms)} ms{timing.encode_cached ? ` · ${T.cached}` : ''}
                  {curData?.meta.model?.device ? ` · ${curData.meta.model.device.toUpperCase()}` : ''}
                </div>
                {morphData && <div>{T.morphLatency(ms(morphData.clientMs))}</div>}
                {rcsData && <div>{T.rcsLatency(ms(rcsData.clientMs))}</div>}
              </div>
            )}
            <button type="button" className="btn sm" style={{ alignSelf: 'flex-start' }} data-testid="demo-bench" disabled={bench.busy} title={T.benchHint} onClick={() => void runBench()}>
              {bench.busy ? T.benchRunning : T.bench}
            </button>
            {bench.err && <div className="alert err">{bt(bench.err)}</div>}
            {bench.res && (
              <div className="small" data-testid="demo-bench-result">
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
        </Section>
      )}
    </>
  );

  const tools = (
    <div className="stage-tools">
      {exportState.busy && <Spinner />}
      <Menu label={i18n.shell.view} icon="view" testId="demo-view-menu">
        <Field group label={T.layout}>
          <Toggle value={layout} onChange={setLayout} options={[{ value: 'single', label: T.layoutSingle }, { value: 'three', label: T.layoutThree }]} />
        </Field>
        <Field group label="|J|">
          <Toggle value={db ? 'db' : 'linear'} onChange={(v) => setDb(v === 'db')} options={[{ value: 'linear', label: T.linear }, { value: 'db', label: T.db }]} />
        </Field>
        {db && (
          <Field label={`${T.range}: ${range} dB`}>
            <input type="range" min={10} max={60} step={5} value={range} onChange={(e) => setRange(Number(e.target.value))} aria-label={T.range} />
          </Field>
        )}
        <Field group label={T.colorScale}>
          <Toggle
            value={scaleMode}
            onChange={(v) => {
              setScaleMode(v);
              if (v === 'fixed') setFixedMax(autoMax);
            }}
            options={[{ value: 'auto', label: T.scaleAuto }, { value: 'fixed', label: T.scaleFixed }]}
          />
        </Field>
        <ColormapField />
      </Menu>
      <Menu label={i18n.shell.more} icon="more" closeOnClick>
        <button type="button" className="menu-item" data-testid="demo-export-download" disabled={exportState.busy} onClick={() => void exportPng('download')}>
          {T.exportDownload}
        </button>
        <button type="button" className="menu-item" data-testid="demo-export-drive" disabled={exportState.busy} title={T.exportDriveTitle} onClick={() => void exportPng('drive')}>
          {T.exportDrive}
        </button>
      </Menu>
    </div>
  );

  const bar = (max: number | null, title: string, titleDb: string) =>
    max ? <Colorbar colormap={cmap} lo={db ? -range : 0} hi={db ? 0 : max} title={db ? titleDb : title} /> : null;

  const dock = diffOn ? (
    <Dock
      title={diff?.available && diff.phi_deg != null ? T.diffTitle(diff.phi_deg.toFixed(0)) : T.diffTitleShort}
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
        {diff?.available && diffValues && refData?.refVertices && ref?.current && bounds && mesh ? (
          <DemoScene
            testId="demo-diff-viewer"
            snapTitle={T.diffTitle((diff.phi_deg ?? phi).toFixed(0))}
            view="iso"
            base={mesh}
            bounds={bounds}
            cameraBounds={{ ...bounds, radius: bounds.radius * 0.62 }}
            near
            gizmo={false}
            vertices={refData.refVertices}
            colors={diffColors}
            incidence={{ thetaDeg: ref.current.theta_deg, phiDeg: ref.current.phi_deg, pol }}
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
        ) : diff && !diff.available ? (
          <div className="row wrap" style={{ padding: '8px 10px 12px' }} data-testid="demo-diff-unavailable">
            <span className="muted">{T.diffReason[diff.reason ?? 'no_reference']}</span>
            {diff.reason === 'geometry' && ref && (
              <button type="button" className="btn sm" onClick={() => setRaw(clampParams(fam.params, ref.params))}>
                {T.goToDesign}
              </button>
            )}
            {diff.reason === 'phi' && ref?.current && (
              <button type="button" className="btn sm" onClick={() => setPhi(ref.current!.phi_deg)}>
                {T.setPhi(ref.current.phi_deg.toFixed(0))}
              </button>
            )}
            {diff.reason === 'frequency' && ref && (
              <button type="button" className="btn sm" onClick={() => setFreq(ref.frequency_hz)}>
                {T.diffSetFreq(formatFrequency(ref.frequency_hz))}
              </button>
            )}
          </div>
        ) : (
          <div className="empty">{T.diffLoading}</div>
        )}
      </div>
    </Dock>
  ) : (
    <Dock
      title={T.rcsShort}
      value={
        sigma != null && (
          <span data-testid="demo-sigma">
            φ {phi.toFixed(0)}°: <b>{sigma.toFixed(1).replace('-', '−')} dBsm</b>
            {showBand && bandAt != null && <span data-testid="demo-sigma-band"> ± {bandAt.toFixed(1)} dB</span>}
            {pinSigma != null && ` · ${T.pinDelta(signed(sigma - pinSigma))}`}
          </span>
        )
      }
      actions={
        <>
          {model && rcs.isFetching && <Spinner />}
          <Toggle value={view} onChange={setView} options={[{ value: 'cartesian', label: T.cartesian }, { value: 'polar', label: T.polar }]} />
          {model && (
            <button
              type="button"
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
        </>
      }
    >
      {model && !cut && !ref?.rcs ? (
        <div style={{ height: 230, display: 'grid', placeItems: 'center' }}>{errorText(rcs.error) ? null : <Loading text={T.rcsWaiting} />}</div>
      ) : model || ref?.rcs ? (
        <div ref={chartRef}>
          <RcsCutChart
            model={cut}
            truth={ref?.rcs ?? null}
            pinned={pin}
            truthLabel={ref ? T.rcsTruth(ref.design) : undefined}
            band={band}
            phiDeg={phi}
            view={view}
            height={view === 'polar' ? 300 : 230}
            onPick={(x) => setPhi(Math.min(phiHi, Math.max(phiLo, Math.round(x))))}
          />
        </div>
      ) : (
        <div className="empty">{T.rcsNone}</div>
      )}
      {model && errorText(rcs.error) && <div className="alert err">{errorText(rcs.error)}</div>}
    </Dock>
  );

  return (
    <Workspace
      title={T.nav}
      section="shape"
      drawer={drawer}
      dock={dock}
      footer={
        model ? (
          <button
            type="button"
            className="btn block"
            data-testid="demo-pin"
            title={T.pinTitle}
            disabled={!pin && (!cut || rcs.isFetching)}
            onClick={() => setPinned(pin || !cut || !model ? null : { rcs: cut, freq, pol, model })}
          >
            {pin ? T.unpin : T.pin}
          </button>
        ) : undefined
      }
    >
      {!mesh || !bounds ? (
        <div className="stage-center">{morphErr ? <div className="alert err">{`${T.geomError}: ${morphErr}`}</div> : <Loading text={T.loadingModel} />}</div>
      ) : (
        <div ref={viewersRef} className={`views ${layout === 'three' ? 'three' : ''} ${showRef ? 'ref' : ''}`}>
          {views.map(({ v, label }, i) => (
            <DemoScene
              key={`m-${v}`}
              testId={i === 0 ? 'demo-viewer' : `demo-viewer-${v}`}
              snapTitle={withView(modelTitle, label)}
              near={layout === 'three' || showRef}
              gizmo={layout === 'single'}
              view={v}
              base={mesh}
              bounds={bounds}
              cameraBounds={camBounds ?? bounds}
              vertices={morphData?.vertices ?? null}
              colors={colors}
              incidence={{ thetaDeg, phiDeg: phi, pol }}
              overlay={
                <>
                  <StageTitle
                    title={
                      <>
                        {i === 0 ? (model ? withView(T.modelCurrent, label) : bt(fam.name)) : label}
                        {i === 0 && busy && (
                          <span style={{ marginLeft: 8, verticalAlign: 'middle' }} data-testid="demo-busy">
                            <Spinner />
                          </span>
                        )}
                      </>
                    }
                  >
                    {i === 0 && curData && (
                      <span
                        data-testid="demo-latency-predict"
                        data-stamp={`${curData.meta.phi_deg}|${curData.meta.pol}|${curData.meta.frequency_hz}|${Object.values(curData.meta.params).join(',')}`}
                      >
                        {T.latency(ms(curData.clientMs))}
                      </span>
                    )}
                    {i === 0 && conf && (
                      <div>
                        {T.confidence}: <ConfidenceBadge c={conf} tolDb={tolDb} testId="demo-conf-badge" />
                      </div>
                    )}
                    {i === 0 && !model && <span data-testid="demo-no-model">{fam.models.length ? T.modelOff : T.noModel}</span>}
                    {i === 0 && curErr && model && (
                      <span className="alert err" role="alert" data-testid="demo-error">
                        {T.error}: {curErr}
                      </span>
                    )}
                    {i === 0 && morphErr && (
                      <span className="alert err" role="alert">
                        {T.geomError}: {morphErr}
                      </span>
                    )}
                    {i === 0 && exportState.msg && (
                      <span className={exportState.err ? 'alert err' : undefined} data-testid="demo-export-msg" style={{ display: 'block', wordBreak: 'break-all' }}>
                        {exportState.msg}
                      </span>
                    )}
                  </StageTitle>
                  {i === 0 && model && warm.isLoading && (
                    <div className="stage-foot">
                      <Loading text={T.loadingModel} />
                    </div>
                  )}
                  {i === 0 && (colors || refColors) && bar(scaleMax, T.legend, T.legendDb)}
                </>
              }
            />
          ))}
          {showRef &&
            ref?.current &&
            refData?.refVertices &&
            views.map(({ v, label }, i) => (
              <DemoScene
                key={`r-${v}`}
                testId={i === 0 ? 'demo-ref-viewer' : `demo-ref-viewer-${v}`}
                snapTitle={withView(refTitle, label)}
                near
                gizmo={false}
                view={v}
                base={mesh}
                bounds={bounds}
                cameraBounds={camBounds ?? bounds}
                vertices={refData.refVertices!}
                colors={refColors}
                incidence={{ thetaDeg: ref.current!.theta_deg, phiDeg: ref.current!.phi_deg, pol }}
                overlay={
                  <StageTitle title={i === 0 ? withView(T.truthShort(ref.design), label) : label}>
                    {i === 0 && (
                      <>
                        φ {ref.current!.phi_deg.toFixed(0)}°
                        {Math.abs(ref.current!.phi_deg - phi) > 0.5 && (
                          <button type="button" className="link" onClick={() => setPhi(ref.current!.phi_deg)}>
                            {T.setPhi(ref.current!.phi_deg.toFixed(0))}
                          </button>
                        )}
                      </>
                    )}
                  </StageTitle>
                }
              />
            ))}
        </div>
      )}
      {tools}
    </Workspace>
  );
}
