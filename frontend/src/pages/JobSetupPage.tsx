import { useEffect, useMemo, useRef, useState } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { tr } from '../i18n/tr';
import { useCreateJob, useGeometries, useMesh } from '../api/hooks';
import { geometryFrequency, usePrefs, useUi } from '../store/ui';
import { Check, Empty, Field, FreqInput, KV, Loading, NumInput, Panel, Toggle } from '../components/ui';
import { AngleSpecInput } from '../components/AngleSpecInput';
import { EstimateBody } from '../components/EstimatePanel';
import { PreviewLegend, SetupPreview } from '../three/SetupPreview';
import { boundsFrom, computeBounds } from '../three/meshUtils';
import {
  buildJobConfig,
  defaultJobForm,
  hasErrors,
  type JobForm,
  selectedPols,
  validateJobForm,
} from '../lib/jobForm';
import { countAngleSpec, incidenceAngles, observationAngles } from '../lib/angles';
import { formatFrequency, formatInt } from '../lib/format';
import { isFailed, isProcessing, isReady } from '../lib/geometry';
import type { Polarization } from '../api/types';

export default function JobSetupPage() {
  const navigate = useNavigate();
  const [search] = useSearchParams();
  const geoms = useGeometries();
  const create = useCreateJob();
  const prefs = usePrefs();
  const { geometryId, setGeometryId, setFrequencyHz } = prefs;
  const pushToast = useUi((s) => s.pushToast);

  const [form, setForm] = useState<JobForm>(() => {
    const gid = search.get('geometry') ?? geometryId;
    return defaultJobForm(gid, geometryFrequency(prefs, gid, geoms.data?.find((g) => g.id === gid)));
  });
  const freqTouched = useRef(false);
  const set = (patch: Partial<JobForm>) => setForm((f) => ({ ...f, ...patch }));
  const [previewIdx, setPreviewIdx] = useState(0);
  const [previewPol, setPreviewPol] = useState<Polarization>('theta');

  // default geometry once the list arrives
  useEffect(() => {
    if (!geoms.data?.length) return;
    if (!form.geometryId || !geoms.data.some((g) => g.id === form.geometryId)) {
      // prefer a geometry that is ready (processing / failed ones cannot be analysed)
      const first = geoms.data.find(isReady) ?? geoms.data[0];
      const gid = first.id;
      setForm((f) => ({ ...f, geometryId: gid, frequencyHz: geometryFrequency(usePrefs.getState(), gid, first) }));
    }
  }, [geoms.data, form.geometryId]);

  const geometry = geoms.data?.find((g) => g.id === form.geometryId) ?? null;

  // the geometry list may arrive after the form was created: adopt the geometry's generation frequency unless the user already typed one
  const geometryMeshFreq = geometry?.mesh_frequency_hz ?? null;
  useEffect(() => {
    if (freqTouched.current || !geometryMeshFreq || geometryMeshFreq <= 0) return;
    setForm((f) => (f.frequencyHz === geometryMeshFreq ? f : { ...f, frequencyHz: geometryMeshFreq }));
  }, [geometry?.id, geometryMeshFreq]);
  const geometryReady = geometry ? isReady(geometry) : true;
  const mesh = useMesh(geometry?.id, geometryReady);
  const bounds = useMemo(
    () => (mesh.data ? computeBounds(mesh.data.vertices) : geometry ? boundsFrom(geometry.bbox_min, geometry.bbox_max) : boundsFrom([-1, -1, -1], [1, 1, 1])),
    [mesh.data, geometry],
  );

  const errors = validateJobForm(form);
  const config = useMemo(() => buildJobConfig(form), [form]);
  const pols = selectedPols(form);

  const incidences = useMemo(
    () => (config ? incidenceAngles(config.excitation.theta_deg, config.excitation.phi_deg) : []),
    [config],
  );
  const observations = useMemo(
    () => (config?.observation ? observationAngles(config.observation.theta_deg, config.observation.phi_deg) : undefined),
    [config],
  );
  const nExc = incidences.length * pols.length;
  const safeIdx = Math.min(previewIdx, Math.max(0, incidences.length - 1));
  const effPol: Polarization = pols.includes(previewPol) ? previewPol : (pols[0] ?? 'theta');

  const canSubmit = !hasErrors(errors) && !!config && !create.isPending && geometryReady;
  const submit = () => {
    if (!config || !form.geometryId) return;
    create.mutate(
      {
        geometry_id: form.geometryId,
        name: form.name.trim() || `${geometry?.name ?? 'Analiz'} · ${formatFrequency(form.frequencyHz)}`,
        config,
      },
      {
        onSuccess: (job) => {
          pushToast('success', tr.setup.started);
          navigate(`/isler/${job.id}`);
        },
      },
    );
  };

  const methodIsMom = form.method === 'mom';
  const showAlpha = form.formulation === 'CFIE' || form.formulation === 'auto';
  const showMlfma = form.method !== 'mom';
  const errList: string[] = [];
  if (errors.geometry) errList.push(tr.setup.errors.noGeometry);
  if (errors.frequency) errList.push(tr.setup.errors.freq);
  if (errors.angles) errList.push(tr.setup.errors.angle);
  if (errors.pols) errList.push(tr.setup.errors.pols);
  if (errors.tol) errList.push(tr.setup.errors.tol);
  if (errors.tooMany) errList.push(tr.setup.errors.tooMany);
  if (errors.directMlfma) errList.push(tr.setup.directOnlyMom);

  if (geoms.isLoading) return <Loading />;
  if (geoms.data && geoms.data.length === 0) {
    return (
      <Panel>
        <Empty>{tr.setup.noGeometry}</Empty>
      </Panel>
    );
  }

  return (
    <>
      <div className="page-title">
        <h1>{tr.setup.title}</h1>
      </div>
      <div className="grid-setup">
        <Panel>
          <form
            className="fieldset"
            onSubmit={(e) => {
              e.preventDefault();
              if (canSubmit) submit();
            }}
          >
            <div className="grid-2">
              <Field label={tr.setup.geometry}>
                <select
                  aria-label={tr.setup.geometry}
                  value={form.geometryId ?? ''}
                  onChange={(e) => {
                    // default frequency = the one this geometry was generated for (still editable)
                    freqTouched.current = false;
                    set({
                      geometryId: e.target.value,
                      frequencyHz: geometryFrequency(prefs, e.target.value, geoms.data?.find((g) => g.id === e.target.value)),
                    });
                    setGeometryId(e.target.value);
                  }}
                >
                  {geoms.data?.map((g) => (
                    <option
                      key={g.id}
                      value={g.id}
                      disabled={!isReady(g)}
                      title={isReady(g) ? undefined : tr.setup.notReadyHint}
                    >
                      {g.name}
                      {isProcessing(g) ? ` — ${tr.geometry.processing}` : isFailed(g) ? ` — ${tr.geometry.failed}` : ''}
                    </option>
                  ))}
                </select>
              </Field>
              {!geometryReady && (
                <div className="alert" role="status" data-testid="geometry-not-ready" style={{ gridColumn: '1 / -1' }}>
                  <span>⏳</span>
                  <span>{tr.setup.notReady}</span>
                </div>
              )}
              <Field label={tr.setup.jobName}>
                <input type="text" value={form.name} onChange={(e) => set({ name: e.target.value })} placeholder="…" />
              </Field>
            </div>

            <div className="section-title">{tr.setup.sections.freq}</div>
            <Field label={tr.setup.frequency}>
              <FreqInput
                valueHz={form.frequencyHz}
                onChange={(hz) => {
                  freqTouched.current = true;
                  set({ frequencyHz: hz });
                  if (hz > 0) setFrequencyHz(hz);
                }}
              />
            </Field>

            <div className="section-title">{tr.setup.sections.formulation}</div>
            <div className="grid-2">
              <Field label={tr.setup.formulation}>
                <select
                  aria-label={tr.setup.formulation}
                  value={form.formulation}
                  onChange={(e) => set({ formulation: e.target.value as JobForm['formulation'] })}
                >
                  <option value="auto">{tr.common.auto}</option>
                  <option value="EFIE">EFIE</option>
                  <option value="MFIE">MFIE</option>
                  <option value="CFIE">CFIE</option>
                </select>
              </Field>
              <Field label={tr.setup.method}>
                <select
                  aria-label={tr.setup.method}
                  value={form.method}
                  onChange={(e) => {
                    const method = e.target.value as JobForm['method'];
                    set({ method, ...(method === 'mlfma' && form.solverType === 'direct' ? { solverType: 'gmres' as const } : {}) });
                  }}
                >
                  <option value="auto">{tr.common.auto}</option>
                  <option value="mom">MoM</option>
                  <option value="mlfma">MLFMA</option>
                </select>
              </Field>
            </div>
            {showAlpha && (
              <Field label={`${tr.setup.alpha}: ${form.alpha.toFixed(2)}`}>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={form.alpha}
                  aria-label={tr.setup.alpha}
                  onChange={(e) => set({ alpha: Number(e.target.value) })}
                />
              </Field>
            )}
            {showMlfma && (
              <div className="grid-2">
                <Field label={tr.setup.mlfmaDigits}>
                  <NumInput aria-label={tr.setup.mlfmaDigits} value={form.mlfmaDigits} onChange={(v) => set({ mlfmaDigits: v })} min={1} max={6} />
                </Field>
                <Field label={tr.setup.leafBox}>
                  <NumInput aria-label={tr.setup.leafBox} value={form.leafBox} onChange={(v) => set({ leafBox: v })} step={0.05} min={0.05} />
                </Field>
              </div>
            )}

            <div className="section-title">{tr.setup.sections.solver}</div>
            <div className="grid-2">
              <Field label={tr.setup.solverType}>
                <select
                  aria-label={tr.setup.solverType}
                  value={form.solverType}
                  onChange={(e) => set({ solverType: e.target.value as JobForm['solverType'] })}
                >
                  <option value="auto">{tr.common.auto}</option>
                  <option value="gmres">GMRES</option>
                  <option value="fgmres">FGMRES</option>
                  <option value="bicgstab">BiCGStab</option>
                  <option value="direct" disabled={form.method === 'mlfma'}>
                    Direct (LU){methodIsMom ? '' : ' — yalnız MoM'}
                  </option>
                </select>
              </Field>
              <Field label={tr.setup.precond}>
                <select
                  aria-label={tr.setup.precond}
                  value={form.preconditioner}
                  disabled={form.solverType === 'direct'}
                  onChange={(e) => set({ preconditioner: e.target.value as JobForm['preconditioner'] })}
                >
                  <option value="auto">{tr.common.auto}</option>
                  <option value="none">{tr.common.none}</option>
                  <option value="block_jacobi">Blok-Jacobi</option>
                  <option value="ilu0">ILU(0)</option>
                  <option value="sai">SAI</option>
                </select>
              </Field>
            </div>
            <div className="grid-3">
              <Field label={tr.setup.restart}>
                <NumInput
                  aria-label={tr.setup.restart}
                  value={form.restart}
                  onChange={(v) => set({ restart: Math.round(v) })}
                  disabled={form.solverType === 'bicgstab' || form.solverType === 'direct'}
                />
              </Field>
              <Field label={tr.setup.tol}>
                <NumInput aria-label={tr.setup.tol} value={form.tol} onChange={(v) => set({ tol: v })} invalid={errors.tol} disabled={form.solverType === 'direct'} />
              </Field>
              <Field label={tr.setup.maxIter}>
                <NumInput aria-label={tr.setup.maxIter} value={form.maxIter} onChange={(v) => set({ maxIter: Math.round(v) })} disabled={form.solverType === 'direct'} />
              </Field>
            </div>

            <div className="section-title">{tr.setup.sections.excitation}</div>
            <Field group label={tr.setup.mode}>
              <Toggle
                value={form.mode}
                onChange={(mode) => set({ mode })}
                options={[
                  { value: 'monostatic', label: tr.setup.monostatic },
                  { value: 'bistatic', label: tr.setup.bistatic },
                ]}
              />
            </Field>
            <AngleSpecInput label={tr.setup.theta} value={form.theta} onChange={(theta) => set({ theta })} />
            <AngleSpecInput label={tr.setup.phi} value={form.phi} onChange={(phi) => set({ phi })} />
            <Field group label={tr.setup.pols}>
              <div className="row" style={{ gap: 18 }}>
                <Check checked={form.polTheta} onChange={(polTheta) => set({ polTheta })}>
                  {tr.setup.polTheta}
                </Check>
                <Check checked={form.polPhi} onChange={(polPhi) => set({ polPhi })}>
                  {tr.setup.polPhi}
                </Check>
              </div>
            </Field>

            {form.mode === 'bistatic' && (
              <>
                <div className="section-title">{tr.setup.sections.observation}</div>
                <AngleSpecInput label={tr.setup.obsTheta} value={form.obsTheta} onChange={(obsTheta) => set({ obsTheta })} />
                <AngleSpecInput label={tr.setup.obsPhi} value={form.obsPhi} onChange={(obsPhi) => set({ obsPhi })} />
              </>
            )}

            <div className="section-title">{tr.setup.sections.outputs}</div>
            <div className="grid-2">
              <Field label={tr.setup.saveCurrents}>
                <select
                  aria-label={tr.setup.saveCurrents}
                  value={form.saveCurrents}
                  onChange={(e) => set({ saveCurrents: e.target.value as JobForm['saveCurrents'] })}
                >
                  <option value="none">{tr.setup.saveCurrentsNone}</option>
                  <option value="first">{tr.setup.saveCurrentsFirst}</option>
                  <option value="all">{tr.setup.saveCurrentsAll}</option>
                </select>
              </Field>
              <Field group label=" ">
                <Check checked={form.saveCoefficients} onChange={(saveCoefficients) => set({ saveCoefficients })}>
                  {tr.setup.saveCoeffs}
                </Check>
              </Field>
            </div>
          </form>
        </Panel>

        <div className="stack">
          <Panel
            title={tr.setup.preview}
            actions={
              pols.length > 1 ? (
                <Toggle<Polarization>
                  value={effPol}
                  onChange={setPreviewPol}
                  options={[
                    { value: 'theta', label: 'θ' },
                    { value: 'phi', label: 'φ' },
                  ]}
                />
              ) : undefined
            }
            noBody
          >
            <SetupPreview
              mesh={mesh.data}
              bounds={bounds}
              incidence={incidences[safeIdx]}
              allIncidences={incidences}
              observations={form.mode === 'bistatic' ? observations : undefined}
              polarization={effPol}
              height={430}
            />
            <div className="panel-body stack" style={{ gap: 8 }}>
              <PreviewLegend showObs={form.mode === 'bistatic'} />
              {incidences.length > 1 && (
                <Field
                  label={`${tr.setup.previewIndex}: ${safeIdx + 1}/${incidences.length} — θ=${incidences[safeIdx]?.theta_deg}°, φ=${incidences[safeIdx]?.phi_deg}°`}
                >
                  <input
                    type="range"
                    min={0}
                    max={incidences.length - 1}
                    value={safeIdx}
                    aria-label={tr.setup.previewIndex}
                    onChange={(e) => setPreviewIdx(Number(e.target.value))}
                  />
                </Field>
              )}
            </div>
          </Panel>

          <div className="grid-2" style={{ alignItems: 'start' }}>
            <Panel title={tr.setup.excitations}>
              <div className="stack" style={{ gap: 10 }}>
                <div className="mono" style={{ fontSize: 28, fontWeight: 700, color: 'var(--accent)' }} data-testid="n-excitations">
                  {formatInt(nExc)}
                </div>
                <KV
                  items={[
                    [tr.setup.incidences, formatInt(incidences.length)],
                    [tr.setup.pols, pols.length],
                    [tr.setup.excitationsDetail, `${incidences.length} × ${pols.length}`],
                    ...(config?.observation
                      ? ([[tr.setup.sections.observation, `${countAngleSpec(config.observation.theta_deg)} × ${countAngleSpec(config.observation.phi_deg)}`]] as [string, string][])
                      : []),
                  ]}
                />
              </div>
            </Panel>
            <Panel title={tr.geometry.estimate.title}>
              {geometry && form.frequencyHz > 0 ? (
                geometryReady ? <EstimateBody geometryId={geometry.id} frequencyHz={form.frequencyHz} /> : <div className="muted">—</div>
              ) : (
                <div className="muted">—</div>
              )}
            </Panel>
          </div>

          {errList.length > 0 && (
            <div className="alert err" role="alert">
              <span>⚠</span>
              <span>{errList.join(' · ')}</span>
            </div>
          )}
          <button className="btn primary" style={{ height: 40, fontSize: 14 }} disabled={!canSubmit} onClick={submit}>
            {create.isPending ? tr.setup.submitting : tr.setup.submit}
          </button>
        </div>
      </div>
    </>
  );
}
