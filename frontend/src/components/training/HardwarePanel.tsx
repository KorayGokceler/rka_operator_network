import { useState, type ReactNode } from 'react';
import { bt, useT } from '../../i18n';
import type { Hardware, ModelSize, ProbeStatus, Tuned } from '../../api/training';
import { formatBytes } from '../../lib/format';
import { formatNum, formatParams, formatShortDuration, formatValue } from '../../lib/training';
import { Check, KV, Panel, ProgressBar, Spinner } from '../ui';


export function HardwareSummary({ hw }: { hw: Hardware }) {
  const t = useT().training;
  const items: [string, ReactNode][] = [];
  if (hw.gpus.length) {
    hw.gpus.forEach((g) =>
      items.push([
        hw.gpus.length > 1 ? `${t.hwGpu} ${g.index}` : t.hwGpu,
        <span key={g.index}>
          {g.name} · {formatBytes(g.memory_total_bytes)}
          {g.memory_free_bytes != null && ` (${t.hwFree} ${formatBytes(g.memory_free_bytes)})`}{' '}
          <span className={`badge ${g.bf16 ? 'ok' : 'cancelled'}`}>{g.bf16 ? t.bf16 : t.noBf16}</span>
        </span>,
      ]),
    );
  } else {
    items.push([t.hwGpu, <span key="nogpu" className="faint">{t.hwNoGpu}</span>]);
  }
  items.push([t.hwCpu, t.hwCores(hw.cpu_count)]);
  items.push([
    t.hwRam,
    `${formatBytes(hw.ram_total_bytes)}${hw.ram_available_bytes != null ? ` (${t.hwFree} ${formatBytes(hw.ram_available_bytes)})` : ''}`,
  ]);
  items.push([
    t.hwDisk,
    <span key="disk" title={hw.cache_dir}>
      {formatBytes(hw.cache_free_bytes)} {t.hwFree}
      {hw.colab && <span className="faint"> · Colab</span>}
    </span>,
  ]);
  return <KV items={items} />;
}

/** "Donanım ve otomatik ayarlar": detected hardware, the auto-tuned values with one-line reasons, the probe. */
export function HardwarePanel(props: {
  hw: Hardware;
  device: 'cpu' | 'gpu';
  autoOn: boolean;
  onAutoOn: (v: boolean) => void;
  tuned: Tuned | null;
  tuning: boolean;
  tuneError: string | null;
  canProbe: boolean;
  probe: ProbeStatus | null;
  probing: boolean;
  onProbe: () => void;
  onCancelProbe: () => void;
  modelSize: ModelSize | null;
  maxSteps: number | null;
}) {
  const t = useT().training;
  const i18n = useT();
  const { tuned, probe } = props;
  const [showTrials, setShowTrials] = useState(false);
  const reasons = tuned ? Object.entries(tuned.reasons) : [];
  const valueOf = (k: string) =>
    k === 'runtime.threads' ? tuned?.runtime.threads : (tuned?.values as Record<string, unknown> | undefined)?.[k];
  const pr = tuned?.probe ?? probe?.result ?? null;
  const sps = tuned?.estimate.steps_per_s ?? (pr?.seconds_per_step ? 1 / pr.seconds_per_step : null);
  const trainSec = sps && props.maxSteps ? props.maxSteps / sps : null;
  const running = probe?.status === 'running' || props.probing;

  return (
    <Panel title={t.hw} className="tr-hw" actions={props.tuning ? <Spinner /> : undefined}>
      <div className="stack" style={{ gap: 12 }} data-testid="hardware-panel">
        <HardwareSummary hw={props.hw} />
        <div className="row wrap">
          <Check checked={props.autoOn} onChange={props.onAutoOn}>
            <b>{t.autoOn}</b>
          </Check>
          <span className="spacer" />
          {running ? (
            <button type="button" className="btn sm" onClick={props.onCancelProbe}>
              {t.cancelProbe}
            </button>
          ) : (
            <button
              type="button"
              className="btn sm primary"
              disabled={!props.canProbe || !props.autoOn}
              title={t.autoBtnHint}
              onClick={props.onProbe}
              data-testid="autotune-probe"
            >
              {t.autoBtn}
            </button>
          )}
        </div>
        <div className="small faint">{props.autoOn ? t.autoHint : t.autoBtnHint}</div>
        {running && probe && (
          <div className="stack" style={{ gap: 4 }}>
            <ProgressBar fraction={probe.fraction || 0} />
            <span className="small muted">{bt(probe.message) || t.probing}</span>
          </div>
        )}
        {probe && (probe.status === 'failed' || probe.status === 'lost') && (
          <div className="alert err">
            {t.probeFailed}: {bt(probe.error || probe.message)}
          </div>
        )}
        {props.tuneError && <div className="alert err">{bt(props.tuneError)}</div>}

        {props.autoOn && tuned && (
          <>
            <div className="row small">
              <span className="muted">{t.chosen}</span>
              <span className={`badge ${tuned.method === 'probe' ? 'ok' : 'cancelled'}`}>
                {tuned.method === 'probe' ? t.methodProbe : t.methodAnalytic}
              </span>
            </div>
            <table className="table tr-table-compact" data-testid="autotune-values">
              <tbody>
                {reasons.map(([k, why]) => (
                  <tr key={k}>
                    <td className="mono" style={{ whiteSpace: 'nowrap' }}>
                      {k.split('.').slice(-1)[0]}
                    </td>
                    <td className="mono tr-ellipsis" title={formatValue(valueOf(k))}>
                      {formatValue(valueOf(k))}
                    </td>
                    <td className="small muted">{bt(why)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {tuned.notes.map((n, i) => (
              <div key={i} className="alert info">
                {bt(n)}
              </div>
            ))}
          </>
        )}

        <KV
          items={[
            [
              t.modelSize,
              props.modelSize?.n_params != null ? (
                <span data-testid="model-size">
                  {formatParams(props.modelSize.n_params)} {t.params} · {formatBytes(props.modelSize.weights_bytes)}
                </span>
              ) : (
                <span className="faint">{bt(props.modelSize?.error) ?? '—'}</span>
              ),
            ],
            ...(tuned?.estimate.peak_bytes
              ? [[t.estMem, `${formatBytes(tuned.estimate.peak_bytes)}${tuned.method === 'probe' ? '' : ' (±)'}`] as [string, string]]
              : []),
            ...(sps
              ? [[t.stepTime, `${formatNum(1 / sps, 3)} ${i18n.units.s} (${formatNum(sps, 3)} ${t.stepsPerS})`] as [string, string]]
              : []),
            ...(trainSec ? [[t.estTime, formatShortDuration(trainSec)] as [string, string]] : []),
          ]}
        />

        {pr && pr.trials.length > 0 && (
          <div>
            <button type="button" className="btn sm ghost" onClick={() => setShowTrials((v) => !v)}>
              {showTrials ? '▾' : '▸'} {t.trials} ({pr.trials.length})
              {pr.device_name ? ` · ${pr.device_name}` : ''}
            </button>
            {showTrials && (
              <table className="table tr-table-compact">
                <thead>
                  <tr>
                    <th>{t.trialCols.batch}</th>
                    <th>{t.trialCols.exc}</th>
                    <th>{t.trialCols.chunk}</th>
                    <th>{t.trialCols.gc}</th>
                    <th>{t.peak}</th>
                    <th>{i18n.units.s}</th>
                  </tr>
                </thead>
                <tbody>
                  {pr.trials.map((tr_, i) => (
                    <tr key={i}>
                      <td>{tr_.batch}</td>
                      <td>{tr_.n_exc}</td>
                      <td>{tr_.exc_chunk}</td>
                      <td>{tr_.grad_checkpoint ? t.yes : t.no}</td>
                      <td>{tr_.oom ? <span className="badge failed">{t.oom}</span> : formatBytes(tr_.peak_bytes)}</td>
                      <td>{tr_.seconds_per_step != null ? formatNum(tr_.seconds_per_step, 3) : ''}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        )}
        {props.device === 'cpu' && props.hw.gpus.length > 0 && (
          <div className="small faint">{t.cpuChosen}</div>
        )}
      </div>
    </Panel>
  );
}
