import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { tr } from '../../i18n/tr';
import {
  cancelProbe,
  getModelSize,
  getStagingPlan,
  runAutotune,
  useProbe,
  usePresetConfig,
  useRunConfig,
  useStartRun,
  type Flat,
  type ModelSize,
  type TrainingOptions,
  type Tuned,
} from '../../api/training';
import { useUi } from '../../store/ui';
import { formatBytes, formatFrequency } from '../../lib/format';
import { RUN_NAME_RE, flatten, sameValue, unflatten } from '../../lib/training';
import { Check, Field, Loading, NumInput, Panel, Toggle } from '../ui';
import { ConfigEditor, type ValueOrigin } from './ConfigEditor';
import { HardwarePanel } from './HardwarePanel';
import { ShardPicker } from './ShardPicker';
import { SystemUsagePanel } from './SystemUsage';

const t = tr.training;
type DeviceChoice = 'auto' | 'cpu' | 'gpu';

/** Keys the backend always sets itself; never carried over from a copied run. */
const NOT_COPIED = new Set(['data.shards', 'data.cache_dir', 'exp_name', 'log_dir']);

function useDebounced<T>(value: T, ms: number): T {
  const [v, setV] = useState(value);
  useEffect(() => {
    const id = setTimeout(() => setV(value), ms);
    return () => clearTimeout(id);
  }, [value, ms]);
  return v;
}

function errText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

/**
 * New training run: shards, preset (+ variant), device, time budget, basic fields, the full hyperparameter editor and
 * the hardware / auto-tuning panel. Auto-tuned values fill keys the user has not edited.
 */
export function NewRunForm(props: { options: TrainingOptions; copyFrom: string | null; onStarted: (id: string) => void }) {
  const { options } = props;
  const hw = options.hardware;
  const pushToast = useUi((s) => s.pushToast);
  const hasGpu = hw.gpus.length > 0;
  const presetIds = options.presets.map((p) => p.id);
  const defaultPreset = hasGpu && presetIds.includes('sunum') ? 'sunum' : 'hizli';

  const [preset, setPresetRaw] = useState(defaultPreset);
  const presetInfo = options.presets.find((p) => p.id === preset);
  const [variant, setVariantRaw] = useState<string | null>(presetInfo?.variants[0] ?? null);
  const [device, setDeviceRaw] = useState<DeviceChoice>('auto');
  const effDevice: 'cpu' | 'gpu' = device === 'auto' ? hw.default_device : device;
  const [name, setName] = useState('');
  const [budgetH, setBudgetH] = useState<number | null>(hasGpu ? 2 : null);
  const [shards, setShards] = useState<string[]>([]);
  const [heldOut, setHeldOut] = useState<number[]>([]);
  const [evalCurrents, setEvalCurrents] = useState(true);
  const [autoOn, setAutoOn] = useState(true);
  const [edits, setEdits] = useState<Flat>({});
  const [tuned, setTuned] = useState<Tuned | null>(null);
  const [tuning, setTuning] = useState(false);
  const [tuneError, setTuneError] = useState<string | null>(null);
  const [probeId, setProbeId] = useState<string | null>(null);
  const [probeStarting, setProbeStarting] = useState(false);
  const [modelSize, setModelSize] = useState<ModelSize | null>(null);
  const [copiedName, setCopiedName] = useState<string | null>(null);

  const pc = usePresetConfig(preset, effDevice, variant);
  const presetFlat = useMemo(() => pc.data?.flat ?? {}, [pc.data]);
  const schema = useMemo(() => pc.data?.schema ?? [], [pc.data]);

  // ---------------------------------------------------------------- preset / device changes reset edits
  const resetDerived = () => {
    if (Object.keys(edits).length) pushToast('info', t.configChanged);
    setEdits({});
    setTuned(null);
    setProbeId(null);
  };
  const setPreset = (p: string) => {
    setPresetRaw(p);
    setVariantRaw(options.presets.find((x) => x.id === p)?.variants[0] ?? null);
    setCopiedName(null);
    resetDerived();
  };
  const setVariant = (v: string | null) => {
    setVariantRaw(v);
    resetDerived();
  };
  const setDevice = (d: DeviceChoice) => {
    setDeviceRaw(d);
    resetDerived();
  };

  // ---------------------------------------------------------------- "copy this run's settings"
  const copyCfg = useRunConfig(props.copyFrom);
  const copied = useRef<string | null>(null);
  useEffect(() => {
    const rc = copyCfg.data;
    if (!rc || !props.copyFrom || copied.current === props.copyFrom || !rc.config) return;
    copied.current = props.copyFrom;
    const p = rc.preset && presetIds.includes(rc.preset) ? rc.preset : preset;
    setPresetRaw(p);
    setVariantRaw(rc.variant ?? options.presets.find((x) => x.id === p)?.variants[0] ?? null);
    if (rc.device === 'cpu' || rc.device === 'gpu') setDeviceRaw(rc.device === 'gpu' && !hasGpu ? 'auto' : rc.device);
    const cur = flatten(rc.config);
    const base = rc.baseline ? flatten(rc.baseline) : {};
    const e: Flat = {};
    for (const [k, v] of Object.entries(cur)) if (!NOT_COPIED.has(k) && !sameValue(v, base[k])) e[k] = v;
    setEdits(e);
    if (rc.shards?.length) {
      const known = new Set(options.files.map((f) => f.path));
      setShards(rc.shards.filter((s) => known.has(s)));
    }
    if (rc.time_budget_s) setBudgetH(Math.round((rc.time_budget_s / 3600) * 10) / 10);
    setAutoOn(false);
    setTuned(null);
    setProbeId(null);
    setCopiedName(rc.id);
  }, [copyCfg.data, props.copyFrom, presetIds, preset, options.presets, options.files, hasGpu]);

  // ---------------------------------------------------------------- effective values
  const { values, origins } = useMemo(() => {
    const v: Flat = { ...presetFlat };
    const o: Record<string, ValueOrigin> = {};
    if (autoOn && tuned) {
      for (const [k, x] of Object.entries(tuned.values)) {
        if (k in presetFlat) {
          v[k] = x;
          o[k] = 'auto';
        }
      }
    }
    for (const [k, x] of Object.entries(edits)) {
      v[k] = x;
      o[k] = 'manual';
    }
    return { values: v, origins: o };
  }, [presetFlat, tuned, autoOn, edits]);

  const setValue = useCallback((key: string, value: unknown) => setEdits((e) => ({ ...e, [key]: value })), []);
  const resetKey = useCallback(
    (key: string) => {
      setEdits((e) => {
        const n = { ...e };
        if (key in n) delete n[key];
        else n[key] = presetFlat[key]; // an auto value: back to the preset value (now a manual choice)
        return n;
      });
    },
    [presetFlat],
  );

  // ---------------------------------------------------------------- frequencies of the selection
  const selFiles = useMemo(() => options.files.filter((f) => shards.includes(f.path)), [options.files, shards]);
  const freqs = useMemo(() => {
    let best: number[] = [];
    for (const f of selFiles) if (f.frequencies_hz.length > best.length) best = f.frequencies_hz;
    return best;
  }, [selFiles]);
  useEffect(() => {
    setHeldOut((h) => h.filter((i) => i < freqs.length));
  }, [freqs.length]);

  // ---------------------------------------------------------------- staging plan (Drive -> local disk)
  const shardsKey = useMemo(() => [...shards].sort().join('\n'), [shards]);
  const staging = useQuery({
    queryKey: ['training', 'staging', shardsKey],
    queryFn: () => getStagingPlan(shards),
    enabled: shards.length > 0,
    staleTime: 15000,
    meta: { silent: true },
  });

  // ---------------------------------------------------------------- auto-tuning (analytic, debounced)
  const tuneReq = useMemo(
    () => ({
      shards,
      preset,
      variant,
      device: effDevice,
      config: unflatten({ ...presetFlat, ...edits }),
      held_out_freqs: heldOut,
      time_budget_h: budgetH,
    }),
    [shards, preset, variant, effDevice, presetFlat, edits, heldOut, budgetH],
  );
  const tuneKey = useDebounced(JSON.stringify(tuneReq), 450);
  const probeRef = useRef<string | null>(null);
  probeRef.current = probeId;
  const seq = useRef(0);
  useEffect(() => {
    if (!autoOn || !pc.data) return;
    const req = JSON.parse(tuneKey) as typeof tuneReq;
    if (!req.shards.length) {
      setTuned(null);
      return;
    }
    const my = ++seq.current;
    setTuning(true);
    runAutotune({ ...req, probe: false, probe_id: probeRef.current })
      .then((r) => {
        if (my !== seq.current) return;
        setTuned(r.tuned ?? null);
        setTuneError(null);
      })
      .catch((e: unknown) => {
        if (my === seq.current) setTuneError(errText(e));
      })
      .finally(() => {
        if (my === seq.current) setTuning(false);
      });
  }, [tuneKey, autoOn, pc.data]);

  // a new selection / preset invalidates an earlier probe
  useEffect(() => {
    setProbeId(null);
  }, [shardsKey, preset, variant, effDevice]);

  const probe = useProbe(probeId);
  useEffect(() => {
    if (probe.data?.status === 'done' && probe.data.tuned) {
      seq.current++; // drop an analytic answer still in flight
      setTuning(false);
      setTuned(probe.data.tuned);
    }
  }, [probe.data]);

  const startProbe = async () => {
    setProbeStarting(true);
    setTuneError(null);
    try {
      const r = await runAutotune({ ...tuneReq, probe: true });
      if (r.probe_id) setProbeId(r.probe_id);
      else if (r.tuned) setTuned(r.tuned);
    } catch (e) {
      setTuneError(errText(e));
    } finally {
      setProbeStarting(false);
    }
  };
  const stopProbe = () => {
    if (probeId) void cancelProbe(probeId).catch(() => undefined);
    setProbeId(null);
  };

  // ---------------------------------------------------------------- live model size
  const modelKey = useDebounced(
    JSON.stringify(Object.fromEntries(Object.entries(values).filter(([k]) => k.startsWith('model.')))),
    400,
  );
  useEffect(() => {
    if (modelKey === '{}') return;
    let cancelled = false;
    const m = unflatten(JSON.parse(modelKey) as Flat).model as Record<string, unknown>;
    getModelSize(m)
      .then((r) => !cancelled && setModelSize(r))
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [modelKey]);

  // ---------------------------------------------------------------- start
  const start = useStartRun();
  const nameOk = !name.trim() || RUN_NAME_RE.test(name.trim());
  const stagingBad = staging.data && !staging.data.ok;
  const canStart = shards.length > 0 && nameOk && !!pc.data && !start.isPending && !stagingBad;
  const submit = () => {
    if (!canStart) return;
    start.mutate(
      {
        name: name.trim() || undefined,
        preset,
        variant,
        device: effDevice,
        shards,
        config: unflatten(values),
        held_out_freqs: heldOut,
        autotune: autoOn && tuned ? { values: tuned.values, reasons: tuned.reasons, runtime: tuned.runtime, notes: tuned.notes, method: tuned.method, estimate: tuned.estimate, probe: tuned.probe } : null,
        threads: autoOn && tuned ? tuned.runtime.threads : undefined,
        time_budget_h: budgetH,
        eval_currents: evalCurrents,
        copied_from: copiedName,
      },
      { onSuccess: (r) => props.onStarted(r.id) },
    );
  };

  const num = (k: string) => (typeof values[k] === 'number' ? (values[k] as number) : 0);
  const basicBadge = (k: string) =>
    origins[k] === 'auto' ? (
      <span className="badge running" title={tuned?.reasons[k]}>
        {t.auto}
      </span>
    ) : null;
  const maxSteps = typeof values['train.max_steps'] === 'number' ? (values['train.max_steps'] as number) : null;

  return (
    <div className="tr-new">
      <div className="stack">
        {copiedName && <div className="alert info">{t.copiedFrom(copiedName)}</div>}
        {options.warnings.map((w) => (
          <div key={w} className="alert">
            {w}
          </div>
        ))}
        <Panel title={t.shards}>
          <ShardPicker files={options.files} selected={shards} onChange={setShards} scanning={options.catalog.scanning} />
          {staging.data?.needed && (
            <div className={`alert ${staging.data.ok ? 'info' : 'err'}`} style={{ marginTop: 10 }} data-testid="staging-info">
              {!staging.data.ok
                ? staging.data.message
                : staging.data.bytes_to_copy > 0
                  ? t.staging(formatBytes(staging.data.bytes_to_copy), formatBytes(staging.data.free_bytes))
                  : t.stagingUpToDate}
            </div>
          )}
        </Panel>

        <Panel title={t.basics}>
          <div className="stack" style={{ gap: 12 }}>
            <Field label={t.preset} group>
              <Toggle
                value={preset}
                onChange={setPreset}
                options={options.presets.map((p) => ({ value: p.id, label: p.label }))}
              />
            </Field>
            {presetInfo && <div className="small faint">{presetInfo.description}</div>}
            <div className="tr-basic-grid">
              {presetInfo && presetInfo.variants.length > 0 && (
                <Field label={t.variant}>
                  <select value={variant ?? ''} onChange={(e) => setVariant(e.target.value || null)}>
                    {presetInfo.variants.map((v) => (
                      <option key={v} value={v}>
                        {v}
                      </option>
                    ))}
                  </select>
                </Field>
              )}
              <Field label={t.device} group>
                <Toggle
                  value={device}
                  onChange={setDevice}
                  options={[
                    { value: 'auto', label: `${t.deviceAuto} (${hw.default_device.toUpperCase()})` },
                    { value: 'gpu', label: t.deviceGpu, disabled: !hasGpu },
                    { value: 'cpu', label: t.deviceCpu },
                  ]}
                />
              </Field>
              <Field label={t.name} hint={!nameOk ? <span style={{ color: 'var(--err)' }}>{t.nameBad}</span> : undefined}>
                <input
                  type="text"
                  value={name}
                  placeholder={t.namePh}
                  className={nameOk ? undefined : 'invalid'}
                  onChange={(e) => setName(e.target.value)}
                  data-testid="run-name"
                />
              </Field>
              <Field label={t.timeBudget} hint={t.timeBudgetHint}>
                <input
                  type="text"
                  inputMode="decimal"
                  value={budgetH ?? ''}
                  placeholder="—"
                  onChange={(e) => {
                    const x = Number(e.target.value.replace(',', '.'));
                    setBudgetH(e.target.value.trim() === '' || !Number.isFinite(x) || x <= 0 ? null : x);
                  }}
                />
              </Field>
            </div>
            {pc.data && (
              <div className="tr-basic-grid">
                <Field label={<>{t.steps} {basicBadge('train.max_steps')}</>}>
                  <NumInput value={num('train.max_steps')} min={1} step={100} onChange={(v) => setValue('train.max_steps', Math.max(1, Math.round(v)))} />
                </Field>
                <Field label={<>{t.batch} {basicBadge('data.batch_size')}</>}>
                  <NumInput value={num('data.batch_size')} min={1} onChange={(v) => setValue('data.batch_size', Math.max(1, Math.round(v)))} />
                </Field>
                <Field label={t.lr}>
                  <NumInput value={num('train.lr')} min={0} step={1e-4} onChange={(v) => setValue('train.lr', v)} />
                </Field>
                <Field label={t.tokens}>
                  <NumInput
                    value={num('data.token_budget')}
                    min={16}
                    step={512}
                    onChange={(v) => setValue('data.token_budget', Math.max(16, Math.round(v)))}
                  />
                </Field>
              </div>
            )}
            {pc.data && preset === 'anchored' && (
              <div className="tr-basic-grid">
                <Field label={t.queries} hint={t.queryHint}>
                  <NumInput value={num('train.rwg_queries')} min={0} step={128}
                    onChange={(v) => setValue('train.rwg_queries', Math.max(0, Math.round(v)))} />
                </Field>
                <Field label={t.fieldInterval} hint={t.intervalHint}>
                  <NumInput value={num('train.full_field_every')} min={1}
                    onChange={(v) => setValue('train.full_field_every', Math.max(1, Math.round(v)))} />
                </Field>
                <Field label={t.currentSteps}>
                  <NumInput value={num('train.current_only_steps')} min={0}
                    onChange={(v) => setValue('train.current_only_steps', Math.max(0, Math.round(v)))} />
                </Field>
                <Field label={t.sharpShare} hint={t.edgeHint}>
                  <NumInput value={num('train.edge_fraction')} min={0} max={0.95} step={0.05}
                    onChange={(v) => setValue('train.edge_fraction', v)} />
                </Field>
              </div>
            )}
            {freqs.length > 1 && (
              <Field label={t.heldOut} hint={t.heldOutHint} group>
                <div className="chips">
                  {freqs.map((f, i) => {
                    const on = heldOut.includes(i);
                    return (
                      <button
                        key={i}
                        type="button"
                        className={`chip ${on ? 'on' : ''}`}
                        disabled={!on && heldOut.length >= freqs.length - 1}
                        onClick={() => setHeldOut((h) => (on ? h.filter((x) => x !== i) : [...h, i].sort((a, b) => a - b)))}
                      >
                        <span className="sw" style={on ? { background: 'var(--warn)' } : undefined} />
                        {formatFrequency(f)}
                      </button>
                    );
                  })}
                </div>
              </Field>
            )}
            <Check checked={evalCurrents} onChange={setEvalCurrents}>
              {t.evalAtEnd}
            </Check>
          </div>
        </Panel>

        <Panel title={t.config} actions={pc.data ? <span className="small faint mono">{pc.data.base_file}</span> : undefined}>
          {pc.isLoading && <Loading />}
          {pc.data && (
            <ConfigEditor
              schema={schema}
              sectionTitles={pc.data.section_titles}
              values={values}
              preset={presetFlat}
              origins={origins}
              reasons={autoOn && tuned ? tuned.reasons : {}}
              onChange={setValue}
              onReset={resetKey}
              onResetAll={() => setEdits({})}
            />
          )}
        </Panel>
      </div>

      <div className="stack tr-new-side">
        <HardwarePanel
          hw={hw}
          device={effDevice}
          autoOn={autoOn}
          onAutoOn={setAutoOn}
          tuned={tuned}
          tuning={tuning}
          tuneError={tuneError}
          canProbe={shards.length > 0 && !!pc.data}
          probe={probe.data ?? null}
          probing={probeStarting}
          onProbe={() => void startProbe()}
          onCancelProbe={stopProbe}
          modelSize={modelSize}
          maxSteps={maxSteps}
        />
        <Panel>
          <div className="stack" style={{ gap: 10 }}>
            {shards.length === 0 && <div className="small faint">{t.needShards}</div>}
            <button type="button" className="btn primary block" disabled={!canStart} onClick={submit} data-testid="start-run">
              {start.isPending ? t.starting : t.start}
            </button>
            {start.error && <div className="alert err">{errText(start.error)}</div>}
            <div className="small faint">
              {t.modelRoot}: <span className="mono">{options.model_root}</span>
            </div>
          </div>
        </Panel>
        <SystemUsagePanel />
      </div>
    </div>
  );
}
