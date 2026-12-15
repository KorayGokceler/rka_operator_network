import { useEffect, useMemo, useState } from 'react';
import { tr } from '../i18n/tr';
import { ApiError } from '../api/client';
import type { Polarization } from '../api/types';
import {
  useDemoBaseMesh,
  useDemoFamilies,
  useDemoMorph,
  useDemoPredict,
  useDemoWarmup,
  type DemoFamily,
  type DemoPayload,
} from '../api/demo';
import { Field, Loading, Panel, Spinner, Toggle } from '../components/ui';
import { Colorbar } from '../components/Colorbar';
import { computeBounds } from '../three/meshUtils';
import { colorizeToBytes, normalizeValues } from '../lib/colormap';
import { clampParams, defaults, formatParam, randomParams, sliderStep } from '../lib/demo';
import { formatFrequency } from '../lib/format';
import { DemoScene } from './demo/DemoScene';
import { RcsCutChart } from './demo/RcsCutChart';

const T = tr.demo;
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
  return e instanceof Error ? e.message : String(e);
}

/** Only payloads that belong to the shown family / mesh are drawn (placeholder data may lag one family behind). */
function fits(p: DemoPayload | undefined, famId: string, nt: number): DemoPayload | null {
  return p && p.meta.family === famId && p.meta.n_triangles === nt ? p : null;
}

export default function DemoPage() {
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
  const thetaDeg = fam.theta_deg.length === 1 ? fam.theta_deg[0] : 90;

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
  const allModels = [...fam.models, ...fam.other_models];
  const modelInfo = allModels.find((m) => m.path === model) ?? null;
  const busy = morph.isFetching || cur.isFetching || (!!model && warm.isFetching);
  const curErr = errorText(cur.error) ?? errorText(warm.error);
  const morphErr = errorText(morph.error) ?? errorText(base.error);

  const legend = scaleMax ? (
    <Colorbar colormap="jet" lo={db ? -range : 0} hi={db ? 0 : scaleMax} title={db ? T.legendDb : T.legend} height={160} />
  ) : null;

  const latency = (
    <div className="overlay-card mono" data-testid="demo-latency" style={{ minWidth: 150 }}>
      {curData ? (
        <div
          style={{ fontSize: 15, fontWeight: 600 }}
          data-testid="demo-latency-predict"
          data-stamp={`${curData.meta.phi_deg}|${curData.meta.pol}|${curData.meta.frequency_hz}|${Object.values(curData.meta.params).join(',')}`}
        >
          {T.latency(ms(curData.clientMs))}
        </div>
      ) : null}
      {curData && (
        <div className="small muted">
          {T.server} {ms(curData.meta.timings.total_ms)} ms{curData.meta.timings.encode_cached ? ` · ${T.cached}` : ''}
          {curData.meta.model?.device ? ` · ${curData.meta.model.device.toUpperCase()}` : ''}
        </div>
      )}
      {morphData && <div className="small muted">{T.morphLatency(ms(morphData.clientMs))}</div>}
      {rcsData && <div className="small muted">{T.rcsLatency(ms(rcsData.clientMs))}</div>}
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
                        {f.name} — {f.n_designs} {T.designs}, N={f.n_unknowns}
                      </option>
                    ))}
                  </select>
                </Field>
              )}
              {props.families.length <= 1 && (
                <div className="small faint" data-testid="demo-family">
                  {T.family}: <span className="mono">{fam.name}</span> · {fam.n_designs} {T.designs} · N = {fam.n_unknowns}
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
            </div>
          </Panel>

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
                    title={p.description}
                  />
                </Field>
              ))}
            </div>
          </Panel>

          <Panel title={T.display}>
            <div className="stack" style={{ gap: 12 }}>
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
          {!mesh || !bounds ? (
            <Panel>
              <Loading text={T.loadingModel} />
            </Panel>
          ) : (
            <div style={{ display: 'grid', gap: 12, gridTemplateColumns: compare && refData?.refVertices ? 'minmax(0,1fr) minmax(0,1fr)' : 'minmax(0,1fr)' }}>
              <DemoScene
                testId="demo-viewer"
                base={mesh}
                bounds={bounds}
                cameraBounds={camBounds ?? bounds}
                vertices={morphData?.vertices ?? null}
                colors={colors}
                incidence={{ thetaDeg, phiDeg: phi, pol }}
                height={compare && refData?.refVertices ? 440 : 520}
                overlay={
                  <>
                    <div className="overlay-tl">
                      <div className="overlay-card small">
                        {model ? `${T.modelCurrent}${modelInfo ? ` · ${modelInfo.name}` : ''}` : T.modelOff}
                        {busy && (
                          <span style={{ marginLeft: 8, verticalAlign: 'middle' }} data-testid="demo-busy">
                            <Spinner />
                          </span>
                        )}
                      </div>
                    </div>
                    <div className="overlay-tr">{latency}</div>
                    {model && warm.isLoading && (
                      <div className="overlay-tl" style={{ top: '45%', left: '35%' }}>
                        <Loading text={T.loadingModel} />
                      </div>
                    )}
                    {legend && <div className="overlay-bl">{legend}</div>}
                  </>
                }
              />
              {compare && refData?.refVertices && ref?.current && (
                <DemoScene
                  testId="demo-ref-viewer"
                  base={mesh}
                  bounds={bounds}
                  cameraBounds={camBounds ?? bounds}
                  vertices={refData.refVertices}
                  colors={refColors}
                  incidence={{ thetaDeg: ref.current.theta_deg, phiDeg: ref.current.phi_deg, pol }}
                  height={440}
                  overlay={
                    <>
                      <div className="overlay-tl">
                        <div className="overlay-card small">
                          {T.truthCurrent(ref.current.phi_deg.toFixed(0))} · <span className="mono">{ref.design}</span>
                        </div>
                      </div>
                      {Math.abs(ref.current.phi_deg - phi) > 0.5 && (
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
            </div>
          )}
          {compare && ref && !ref.current && <div className="small muted">{T.noTruthCurrent}</div>}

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
              </div>
            }
          >
            {model || ref?.rcs ? (
              <RcsCutChart
                model={rcsData?.meta.rcs ?? null}
                truth={ref?.rcs ?? null}
                truthLabel={ref ? T.rcsTruth(ref.design) : undefined}
                phiDeg={phi}
                view={view}
                height={300}
              />
            ) : (
              <div className="empty">{T.rcsNone}</div>
            )}
            {model && errorText(rcs.error) && <div className="alert err">{errorText(rcs.error)}</div>}
          </Panel>
        </div>
      </div>
      <div className="small faint">
        {T.device}: {props.device.toUpperCase()}
      </div>
    </div>
  );
}
