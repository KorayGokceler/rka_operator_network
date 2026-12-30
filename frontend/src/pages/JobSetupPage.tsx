import { useEffect, useMemo, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { useGo } from '../lib/useGo';
import { useT } from '../i18n';
import { useCreateJob, useEstimate, useGeometries, useMesh } from '../api/hooks';
import { geometryFrequency, usePrefs, useUi } from '../store/ui';
import { Check, Empty, Field, FreqInput, Loading, NumInput, Toggle } from '../components/ui';
import { Menu, Section, StageTitle, Workspace } from '../components/Shell';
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
import { formatBytes, formatFrequency, formatInt } from '../lib/format';
import { isFailed, isProcessing, isReady } from '../lib/geometry';
import type { Polarization } from '../api/types';

export default function JobSetupPage() {
  const i18n = useT();
  const navigate = useGo();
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
    setFrequencyHz(form.frequencyHz); // the next mesh check of an uploaded file starts here
    create.mutate(
      {
        geometry_id: form.geometryId,
        name: form.name.trim() || `${geometry?.name ?? i18n.setup.defaultName} · ${formatFrequency(form.frequencyHz)}`,
        config,
      },
      {
        onSuccess: (job) => {
          pushToast('success', i18n.setup.started);
          navigate(`/isler/${job.id}`);
        },
      },
    );
  };

  const methodIsMom = form.method === 'mom';
  const showAlpha = form.formulation === 'CFIE' || form.formulation === 'auto';
  const showMlfma = form.method !== 'mom';
  const errList: string[] = [];
  if (errors.geometry) errList.push(i18n.setup.errors.noGeometry);
  if (errors.frequency) errList.push(i18n.setup.errors.freq);
  if (errors.angles) errList.push(i18n.setup.errors.angle);
  if (errors.pols) errList.push(i18n.setup.errors.pols);
  if (errors.tol) errList.push(i18n.setup.errors.tol);
  if (errors.tooMany) errList.push(i18n.setup.errors.tooMany);
  if (errors.directMlfma) errList.push(i18n.setup.directOnlyMom);

  const est = useEstimate(geometryReady ? geometry?.id : undefined, form.frequencyHz);
  const inc = incidences[safeIdx];

  if (geoms.isLoading) return <Loading />;
  if (geoms.data && geoms.data.length === 0) {
    return (
      <div className="page">
        <Empty>{i18n.setup.noGeometry}</Empty>
      </div>
    );
  }

  const yesNo = (auto: boolean, v: string) => (auto ? i18n.common.auto : v);
  const solverValue =
    form.formulation === 'auto' && form.method === 'auto' && form.solverType === 'auto' && form.preconditioner === 'auto'
      ? i18n.common.auto
      : [
          yesNo(form.formulation === 'auto', form.formulation),
          yesNo(form.method === 'auto', form.method === 'mom' ? 'MoM' : 'MLFMA'),
          yesNo(form.solverType === 'auto', form.solverType === 'direct' ? 'LU' : form.solverType.toUpperCase()),
        ].join(' · ');
  const savedValue = { none: i18n.setup.saveCurrentsNone, first: i18n.setup.saveCurrentsFirst, all: i18n.setup.saveCurrentsAll }[form.saveCurrents];

  const drawer = (
    <>
      <Section id="geometry" title={i18n.setup.geometry} value={geometry?.name}>
        <div className="fieldset">
              <Field label={i18n.setup.geometry}>
                <select
                  aria-label={i18n.setup.geometry}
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
                      title={isReady(g) ? undefined : i18n.setup.notReadyHint}
                    >
                      {g.name}
                      {isProcessing(g) ? ` — ${i18n.geometry.processing}` : isFailed(g) ? ` — ${i18n.geometry.failed}` : ''}
                    </option>
                  ))}
                </select>
              </Field>
        </div>
      </Section>
      <Section id="frequency" title={i18n.setup.frequency} value={formatFrequency(form.frequencyHz)} warn={errors.frequency}>
            <Field label={i18n.setup.frequency}>
              <FreqInput
                valueHz={form.frequencyHz}
                onChange={(hz) => {
                  freqTouched.current = true;
                  set({ frequencyHz: hz });
                  if (hz > 0) setFrequencyHz(hz);
                }}
              />
            </Field>

      </Section>
      <Section
        id="excitation"
        title={i18n.setup.sections.excitation}
        warn={errors.angles}
        value={`${form.mode === 'monostatic' ? i18n.setup.monostatic : i18n.setup.bistatic} · ${i18n.setup.directions(incidences.length)}`}
      >
        <div className="fieldset">
            <Field group label={i18n.setup.mode}>
              <Toggle
                value={form.mode}
                onChange={(mode) => set({ mode })}
                options={[
                  { value: 'monostatic', label: i18n.setup.monostatic },
                  { value: 'bistatic', label: i18n.setup.bistatic },
                ]}
              />
            </Field>
            <AngleSpecInput label={i18n.setup.theta} value={form.theta} onChange={(theta) => set({ theta })} />
            <AngleSpecInput label={i18n.setup.phi} value={form.phi} onChange={(phi) => set({ phi })} />
            {form.mode === 'bistatic' && (
              <>
                <AngleSpecInput label={i18n.setup.obsTheta} value={form.obsTheta} onChange={(obsTheta) => set({ obsTheta })} />
                <AngleSpecInput label={i18n.setup.obsPhi} value={form.obsPhi} onChange={(obsPhi) => set({ obsPhi })} />
              </>
            )}
        </div>
      </Section>
      <Section id="pols" title={i18n.setup.pol} value={pols.map((p) => (p === 'theta' ? 'θ' : 'φ')).join(', ') || '—'} warn={errors.pols}>
            <Field group label={i18n.setup.pols}>
              <div className="row" style={{ gap: 18 }}>
                <Check checked={form.polTheta} onChange={(polTheta) => set({ polTheta })}>
                  {i18n.setup.polTheta}
                </Check>
                <Check checked={form.polPhi} onChange={(polPhi) => set({ polPhi })}>
                  {i18n.setup.polPhi}
                </Check>
              </div>
            </Field>

      </Section>
      <Section id="solver" title={i18n.setup.solver} value={solverValue} warn={errors.tol || errors.directMlfma}>
        <div className="fieldset">
            <div className="grid-2">
              <Field label={i18n.setup.formulation}>
                <select
                  aria-label={i18n.setup.formulation}
                  value={form.formulation}
                  onChange={(e) => set({ formulation: e.target.value as JobForm['formulation'] })}
                >
                  <option value="auto">{i18n.common.auto}</option>
                  <option value="EFIE">EFIE</option>
                  <option value="MFIE">MFIE</option>
                  <option value="CFIE">CFIE</option>
                </select>
              </Field>
              <Field label={i18n.setup.method}>
                <select
                  aria-label={i18n.setup.method}
                  value={form.method}
                  onChange={(e) => {
                    const method = e.target.value as JobForm['method'];
                    set({ method, ...(method === 'mlfma' && form.solverType === 'direct' ? { solverType: 'gmres' as const } : {}) });
                  }}
                >
                  <option value="auto">{i18n.common.auto}</option>
                  <option value="mom">MoM</option>
                  <option value="mlfma">MLFMA</option>
                </select>
              </Field>
            </div>
            {showAlpha && (
              <Field label={`${i18n.setup.alpha}: ${form.alpha.toFixed(2)}`}>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={form.alpha}
                  aria-label={i18n.setup.alpha}
                  onChange={(e) => set({ alpha: Number(e.target.value) })}
                />
              </Field>
            )}
            {showMlfma && (
              <div className="grid-2">
                <Field label={i18n.setup.mlfmaDigits}>
                  <NumInput aria-label={i18n.setup.mlfmaDigits} value={form.mlfmaDigits} onChange={(v) => set({ mlfmaDigits: v })} min={1} max={6} />
                </Field>
                <Field label={i18n.setup.leafBox}>
                  <NumInput aria-label={i18n.setup.leafBox} value={form.leafBox} onChange={(v) => set({ leafBox: v })} step={0.05} min={0.05} />
                </Field>
              </div>
            )}

            <div className="grid-2">
              <Field label={i18n.setup.solverType}>
                <select
                  aria-label={i18n.setup.solverType}
                  value={form.solverType}
                  onChange={(e) => set({ solverType: e.target.value as JobForm['solverType'] })}
                >
                  <option value="auto">{i18n.common.auto}</option>
                  <option value="gmres">GMRES</option>
                  <option value="fgmres">FGMRES</option>
                  <option value="bicgstab">BiCGStab</option>
                  <option value="direct" disabled={form.method === 'mlfma'}>
                    {i18n.setup.direct}{methodIsMom ? '' : ` — ${i18n.setup.onlyMom}`}
                  </option>
                </select>
              </Field>
              <Field label={i18n.setup.precond}>
                <select
                  aria-label={i18n.setup.precond}
                  value={form.preconditioner}
                  disabled={form.solverType === 'direct'}
                  onChange={(e) => set({ preconditioner: e.target.value as JobForm['preconditioner'] })}
                >
                  <option value="auto">{i18n.common.auto}</option>
                  <option value="none">{i18n.common.none}</option>
                  <option value="block_jacobi">{i18n.setup.blockJacobi}</option>
                  <option value="ilu0">ILU(0)</option>
                  <option value="sai">SAI</option>
                </select>
              </Field>
            </div>
            <div className="grid-3">
              <Field label={i18n.setup.restart}>
                <NumInput
                  aria-label={i18n.setup.restart}
                  value={form.restart}
                  onChange={(v) => set({ restart: Math.round(v) })}
                  disabled={form.solverType === 'bicgstab' || form.solverType === 'direct'}
                />
              </Field>
              <Field label={i18n.setup.tol}>
                <NumInput aria-label={i18n.setup.tol} value={form.tol} onChange={(v) => set({ tol: v })} invalid={errors.tol} disabled={form.solverType === 'direct'} />
              </Field>
              <Field label={i18n.setup.maxIter}>
                <NumInput aria-label={i18n.setup.maxIter} value={form.maxIter} onChange={(v) => set({ maxIter: Math.round(v) })} disabled={form.solverType === 'direct'} />
              </Field>
            </div>

        </div>
      </Section>
      <Section id="outputs" title={i18n.setup.sections.outputs} value={`${i18n.setup.currentsShort}: ${savedValue}`}>
        <div className="fieldset">
              <Field label={i18n.setup.saveCurrents}>
                <select
                  aria-label={i18n.setup.saveCurrents}
                  value={form.saveCurrents}
                  onChange={(e) => set({ saveCurrents: e.target.value as JobForm['saveCurrents'] })}
                >
                  <option value="none">{i18n.setup.saveCurrentsNone}</option>
                  <option value="first">{i18n.setup.saveCurrentsFirst}</option>
                  <option value="all">{i18n.setup.saveCurrentsAll}</option>
                </select>
              </Field>
              <Field group label={i18n.setup.coeffs}>
                <Check checked={form.saveCoefficients} onChange={(saveCoefficients) => set({ saveCoefficients })}>
                  {i18n.setup.saveCoeffs}
                </Check>
              </Field>
              <Field label={i18n.setup.jobName}>
                <input type="text" value={form.name} onChange={(e) => set({ name: e.target.value })} placeholder="…" />
              </Field>
        </div>
      </Section>
      {geometry && geometryReady && form.frequencyHz > 0 && (
        <Section
          id="mesh"
          title={i18n.geometry.estimate.title}
          value={est.data ? (est.data.mesh_ok ? i18n.geometry.estimate.ok : i18n.geometry.estimate.coarse) : undefined}
          warn={est.data ? !est.data.mesh_ok : false}
        >
          <EstimateBody geometryId={geometry.id} frequencyHz={form.frequencyHz} />
        </Section>
      )}
    </>
  );

  return (
    <Workspace
      title={i18n.setup.title}
      drawer={drawer}
      footer={
        <>
          {!geometryReady && (
            <div className="alert" role="status" data-testid="geometry-not-ready">
              {i18n.setup.notReady}
            </div>
          )}
          {errList.length > 0 ? (
            <div className="alert err" role="alert">
              {errList.join(' · ')}
            </div>
          ) : (
            <div className="small muted" title={`${i18n.setup.excitationsDetail}: ${incidences.length} × ${pols.length}`}>
              <span data-testid="n-excitations">{formatInt(nExc)}</span> {i18n.setup.excitationUnit}
              {config?.observation && ` · ${countAngleSpec(config.observation.theta_deg) * countAngleSpec(config.observation.phi_deg)} ${i18n.setup.observationUnit}`}
              {est.data && ` · N ${formatInt(est.data.n_unknowns)} · ${formatBytes(est.data.estimated_memory_bytes)}`}
            </div>
          )}
          <button type="button" className="btn primary block" disabled={!canSubmit} onClick={submit}>
            {create.isPending ? i18n.setup.submitting : i18n.setup.submit}
          </button>
        </>
      }
    >
      <SetupPreview
        mesh={mesh.data}
        bounds={bounds}
        incidence={inc}
        allIncidences={incidences}
        observations={form.mode === 'bistatic' ? observations : undefined}
        polarization={effPol}
        overlay={
          <>
            <StageTitle title={geometry?.name}>
              {formatFrequency(form.frequencyHz)}
              {inc && ` · θ ${inc.theta_deg}°, φ ${inc.phi_deg}°`}
            </StageTitle>
            <div className="stage-tools">
              <Menu label={i18n.shell.view} icon="view">
                {pols.length > 1 && (
                  <div className="menu-row">
                    <span>{i18n.setup.pol}</span>
                    <Toggle<Polarization>
                      value={effPol}
                      onChange={setPreviewPol}
                      options={[
                        { value: 'theta', label: 'θ' },
                        { value: 'phi', label: 'φ' },
                      ]}
                    />
                  </div>
                )}
                <PreviewLegend showObs={form.mode === 'bistatic'} />
              </Menu>
            </div>
            {incidences.length > 1 && (
              <div className="stage-foot">
                <input
                  type="range"
                  className="accent"
                  style={{ width: 'min(420px, 100%)' }}
                  min={0}
                  max={incidences.length - 1}
                  value={safeIdx}
                  aria-label={i18n.setup.previewIndex}
                  title={i18n.setup.previewIndex}
                  onChange={(e) => setPreviewIdx(Number(e.target.value))}
                />
              </div>
            )}
          </>
        }
      />
    </Workspace>
  );
}
