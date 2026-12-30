import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { bt, useT } from '../../i18n';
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
import { formatBytes, formatFrequency, formatInt } from '../../lib/format';
import { RUN_NAME_RE, flatten, formatParams, formatShortDuration, sameValue, unflatten } from '../../lib/training';
import { Check, Field, KV, Loading, NumInput, Panel, ProgressBar, Toggle } from '../ui';
import { ConfigEditor, type ValueOrigin } from './ConfigEditor';
import { HardwarePanel } from './HardwarePanel';
import { ShardPicker } from './ShardPicker';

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
 * New training run: data set, type of training, name and time; every other setting is chosen for the data set and the
 * hardware and can be changed under "Gelişmiş ayarlar". A time target is met by measuring the speed before the start.
 */
export function NewRunForm(props: { options: TrainingOptions; copyFrom: string | null; onStarted: (id: string) => void }) {
  const i18n = useT();
  const t = i18n.training;
  const { options } = props;
  const hw = options.hardware;
  const pushToast = useUi((s) => s.pushToast);
  const hasGpu = hw.gpus.length > 0;
  const presetIds = options.presets.map((p) => p.id);
  const defaultPreset = presetIds.includes('onerilen') ? 'onerilen' : (options.presets[0]?.id ?? 'hizli');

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
  const [starting, setStarting] = useState(false);
  const [advanced, setAdvanced] = useState(false);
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
  const shownPresets = options.presets.filter((p) => !p.hidden || p.id === preset);
  const nameOk = !name.trim() || RUN_NAME_RE.test(name.trim());
  const stagingBad = staging.data && !staging.data.ok;
  const canStart = shards.length > 0 && nameOk && !!pc.data && !start.isPending && !starting && !stagingBad;
  const send = () => {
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
  /** A time target needs the measured speed: measure first (once), then start with the measured settings. */
  const measured = tuned?.method === 'probe';
  const submit = () => {
    if (!canStart) return;
    if (autoOn && budgetH && !measured) {
      setStarting(true);
      void startProbe();
    } else send();
  };
  const probeStatus = probe.data?.status;
  useEffect(() => {
    if (!starting) return;
    if (tuneError || probeStatus === 'failed' || probeStatus === 'lost') setStarting(false);
    else if (measured) {
      setStarting(false);
      send();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- runs when the measurement ends
  }, [starting, measured, tuneError, probeStatus]);

  const num = (k: string) => (typeof values[k] === 'number' ? (values[k] as number) : 0);
  const basicBadge = (k: string) =>
    origins[k] === 'auto' ? (
      <span className="badge running" title={bt(tuned?.reasons[k]) ?? undefined}>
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
            {bt(w)}
          </div>
        ))}
        <Panel title={t.shards}>
          <ShardPicker files={options.files} selected={shards} onChange={setShards} scanning={options.catalog.scanning} />
          {staging.data?.needed && (
            <div className={`alert ${staging.data.ok ? 'info' : 'err'}`} style={{ marginTop: 10 }} data-testid="staging-info">
              {!staging.data.ok
                ? bt(staging.data.message)
                : staging.data.bytes_to_copy > 0
                  ? t.staging(formatBytes(staging.data.bytes_to_copy), formatBytes(staging.data.free_bytes))
                  : t.stagingUpToDate}
            </div>
          )}
        </Panel>

        <Panel title={t.basics}>
          <div className="stack" style={{ gap: 14 }}>
            <Field label={t.preset} group>
              <Toggle value={preset} onChange={setPreset} options={shownPresets.map((p) => ({ value: p.id, label: bt(p.label) }))} />
            </Field>
            {presetInfo?.description && <div className="small faint">{bt(presetInfo.description)}</div>}
            <div className="tr-basic-grid">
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
              {hasGpu && (
                <Field label={t.device} group>
                  <Toggle
                    value={effDevice}
                    onChange={setDevice}
                    options={[
                      { value: 'gpu', label: t.deviceGpu },
                      { value: 'cpu', label: t.deviceCpu },
                    ]}
                  />
                </Field>
              )}
            </div>
          </div>
        </Panel>

        <button type="button" className="btn ghost" style={{ alignSelf: 'flex-start' }} aria-expanded={advanced} onClick={() => setAdvanced((x) => !x)} data-testid="advanced">
          {advanced ? '▾' : '▸'} {t.advanced}
          {Object.keys(edits).length > 0 && ` · ${t.nChanged(Object.keys(edits).length)}`}
        </button>
        {advanced && (
          <>
            <Panel>
              <div className="stack" style={{ gap: 14 }}>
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
            <Panel title={t.config}>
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
          </>
        )}
      </div>

      <div className="stack tr-new-side">
        <Panel>
          <div className="stack" style={{ gap: 12 }}>
            <KV
              items={[
                [t.hwData, selFiles.length ? t.nDesigns(formatInt(selFiles.reduce((a, f) => a + (f.n_designs || 0), 0))) : '—'],
                [effDevice === 'gpu' ? t.hwGpu : t.hwCpu, effDevice === 'gpu' ? (hw.gpus[0]?.name ?? '—') : t.hwCores(hw.cpu_count)],
                [t.modelSize, modelSize?.n_params != null ? `${formatParams(modelSize.n_params)} ${t.params}` : '—'],
                [t.estTime, budgetH ? formatShortDuration(budgetH * 3600) : tuned?.estimate.train_seconds ? formatShortDuration(tuned.estimate.train_seconds) : '—'],
              ]}
            />
            {starting && (
              <div className="stack" style={{ gap: 4 }} data-testid="measuring">
                <ProgressBar label={i18n.a11y.measure} fraction={probe.data?.fraction || 0} />
                <div className="row small muted">
                  <span>{t.measuring}</span>
                  <span className="spacer" />
                  <button
                    type="button"
                    className="btn sm"
                    onClick={() => {
                      setStarting(false);
                      stopProbe();
                    }}
                  >
                    {t.cancelProbe}
                  </button>
                </div>
              </div>
            )}
            {!starting && (probeStatus === 'failed' || probeStatus === 'lost') && (
              <div className="alert err">
                {t.probeFailed}: {bt(probe.data?.error || probe.data?.message)}
              </div>
            )}
            {tuneError && <div className="alert err">{bt(tuneError)}</div>}
            {shards.length === 0 && <div className="small faint">{t.needShards}</div>}
            <button type="button" className="btn primary block" disabled={!canStart} onClick={submit} data-testid="start-run">
              {start.isPending || starting ? t.starting : t.start}
            </button>
            {start.error && <div className="alert err">{bt(errText(start.error))}</div>}
          </div>
        </Panel>
      </div>
    </div>
  );
}
