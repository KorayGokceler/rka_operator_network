import { Link } from 'react-router-dom';
import { useEffect, useState, type ReactNode } from 'react';
import { bt, useT } from '../../i18n';
import {
  isActive,
  useResumeRun,
  useRunConfig,
  useRunLog,
  useRunMetrics,
  useStopRun,
  type EvalResult,
  type RunSummary,
} from '../../api/training';
import { formatBytes, formatDateTime, formatInt } from '../../lib/format';
import { formatNum, formatPercent, formatShortDuration, formatValue, statusClass } from '../../lib/training';
import { KV, Loading, Panel, ProgressBar } from '../ui';
import { ConfigDiffTable } from './ConfigEditor';
import { RunCharts } from './RunCharts';


export function RunStatusBadge({ s }: { s: RunSummary['status'] }) {
  const t = useT().training;
  return (
    <span className={`badge ${statusClass(s)}`} data-testid="run-status">
      {isActive(s) && <span className="dot" />}
      {t.status[s] ?? s}
    </span>
  );
}

function Tile(props: { label: string; value: ReactNode; sub?: ReactNode; testId?: string }) {
  return (
    <div className="tr-tile" data-testid={props.testId}>
      <div className="small muted">{props.label}</div>
      <div className="tr-tile-v mono">{props.value}</div>
      {props.sub && <div className="small faint">{props.sub}</div>}
    </div>
  );
}

function EvalTable({ ev }: { ev: EvalResult }) {
  const names = useT().dataset.splits;
  const t = useT().training;
  const splits = Object.entries(ev.splits ?? {});
  if (!splits.length) return <div className="small faint">{bt(ev.error) ?? t.evalRunning}</div>;
  const freqKeys = Array.from(
    new Set(splits.flatMap(([, s]) => Object.keys(s.coef_rel_l2_per_frequency ?? {}))),
  ).sort((a, b) => Number(a) - Number(b));
  return (
    <div className="stack" style={{ gap: 10 }}>
      <table className="table tr-table-compact" data-testid="eval-table">
        <thead>
          <tr>
            <th>{t.evalSplit}</th>
            <th>{t.evalRms}</th>
            <th>{t.evalSector}</th>
            <th>{t.evalSpearman}</th>
            <th>{t.evalCur}</th>
            <th>{t.evalCurMed}</th>
            <th>{t.evalCurP90}</th>
            <th>{t.evalNexc}</th>
          </tr>
        </thead>
        <tbody>
          {splits.map(([name, s]) => (
            <tr key={name}>
              <td>
                <b>{names[name] ?? name}</b>
                {s.n_items != null && <span className="faint small"> ({s.n_items})</span>}
              </td>
              <td className="mono">{formatNum(s.rms_db, 3)}</td>
              <td className="mono">{formatNum(s.sector_err_db, 3)}</td>
              <td className="mono">{formatNum(s.spearman, 3)}</td>
              <td className="mono">
                <b>{formatPercent(s.coef_rel_l2)}</b>
              </td>
              <td className="mono">{formatPercent(s.coef_rel_l2_median)}</td>
              <td className="mono">{formatPercent(s.coef_rel_l2_p90)}</td>
              <td className="mono">{s.n_exc != null ? formatInt(s.n_exc) : '—'}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {freqKeys.length > 1 && (
        <>
          <div className="small muted">{t.perFreq}</div>
          <table className="table tr-table-compact">
            <thead>
              <tr>
                <th>{t.evalSplit}</th>
                {freqKeys.map((f) => (
                  <th key={f}>{formatNum(Number(f) / 1e9, 4)} GHz</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {splits.map(([name, s]) => (
                <tr key={name}>
                  <td>{names[name] ?? name}</td>
                  {freqKeys.map((f) => (
                    <td key={f} className="mono">
                      {formatPercent(s.coef_rel_l2_per_frequency?.[f])}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
      {ev.error && <div className="alert err">{bt(ev.error)}</div>}
    </div>
  );
}

/** Status, actions, live curves, evaluation, auto-tuning record, config and log of one run. */
export function RunDetail(props: { run: RunSummary; onCopy: (id: string) => void }) {
  const i18n = useT();
  const t = i18n.training;
  const { run } = props;
  const active = isActive(run.status);
  const metrics = useRunMetrics(run.id, active);
  const rc = useRunConfig(run.id);
  const [details, setDetails] = useState(false);
  const [showLog, setShowLog] = useState(false);
  const log = useRunLog(run.id, active, showLog);
  const stop = useStopRun();
  const resume = useResumeRun();
  const [logY, setLogY] = useState(true);
  const [resumeSteps, setResumeSteps] = useState('');
  const [showFull, setShowFull] = useState(false);

  const m = metrics.data;
  // the run list (polled every 2 s while a run is active) carries the current status; metrics only the curves
  const r = run;
  const refetchMetrics = metrics.refetch;
  useEffect(() => {
    void refetchMetrics(); // final curves / evaluation once the status changes (e.g. training -> stopped)
  }, [run.status, refetchMetrics]);
  const frac = r.total_steps ? Math.min(1, r.step / r.total_steps) : 0;
  const testCur = r.eval?.splits?.test?.coef_rel_l2;
  const ph = r.phase ?? {};

  const onStop = () => {
    if (window.confirm(t.stopConfirm)) stop.mutate(r.id);
  };
  const onResume = () => {
    const n = Number(resumeSteps);
    resume.mutate({ id: r.id, maxSteps: resumeSteps.trim() && Number.isFinite(n) && n > 0 ? Math.round(n) : null });
  };

  return (
    <div className="stack" data-testid="run-detail">
      <Panel
        title={
          <span className="row" style={{ gap: 8 }}>
            <span className="mono">{r.name}</span>
            {/* a model that was only added has no run state: "unknown" would read like an error */}
            {!(r.source === 'external' && r.status === 'unknown') && <RunStatusBadge s={r.status} />}
            {r.source === 'external' && <span className="badge cancelled">{t.external}</span>}
          </span>
        }
        actions={
          <div className="row wrap" style={{ gap: 6 }}>
            {r.can_stop && (
              <button type="button" className="btn sm danger" onClick={onStop} disabled={stop.isPending} data-testid="stop-run">
                {t.stop}
              </button>
            )}
            {r.can_resume && (
              <>
                <input
                  type="text"
                  inputMode="numeric"
                  value={resumeSteps}
                  onChange={(e) => setResumeSteps(e.target.value)}
                  placeholder={t.resumeSteps}
                  title={t.resumeSteps}
                  style={{ width: 170, height: 26 }}
                />
                <button type="button" className="btn sm primary" onClick={onResume} disabled={resume.isPending} data-testid="resume-run">
                  {t.resume}
                </button>
              </>
            )}
            {r.in_model_list && r.best && (
              <Link className="btn sm primary" to="/tasarim">
                {t.useModel}
              </Link>
            )}
            {rc.data?.config && (
              <button type="button" className="btn sm" onClick={() => props.onCopy(r.id)}>
                {t.copy}
              </button>
            )}
          </div>
        }
      >
        <div className="stack" style={{ gap: 12 }}>
          {r.error && <div className="alert err">{bt(r.error)}</div>}
          {r.status === 'staging' && ph.total_bytes != null && (
            <div className="stack" style={{ gap: 4 }}>
              <ProgressBar label={i18n.a11y.copy} fraction={ph.total_bytes ? (ph.copied_bytes ?? 0) / ph.total_bytes : 0} />
              <span className="small muted">
                {t.stagingProgress(formatBytes(ph.copied_bytes ?? 0), formatBytes(ph.total_bytes))}
                {ph.file ? ` · ${ph.file}` : ''}
              </span>
            </div>
          )}
          {r.status === 'evaluating' && ph.split && (
            <div className="small muted">{t.evalProgress(ph.split, ph.split_index ?? 0, ph.n_splits ?? 1)}</div>
          )}
          {r.status === 'preparing' && ph.message && <div className="small muted">{bt(ph.message)}</div>}
          <div className="tr-tiles">
            <Tile
              label={t.step}
              testId="tile-step"
              value={`${formatInt(r.step)}${r.total_steps ? ` / ${formatInt(r.total_steps)}` : ''}`}
              sub={r.total_steps ? <ProgressBar label={i18n.a11y.training} fraction={frac} ok={r.status === 'finished'} /> : undefined}
            />
            <Tile
              label={t.speed}
              value={r.steps_per_s != null ? `${formatNum(r.steps_per_s, 3)} ${t.stepsPerS}` : '—'}
              sub={r.precision ? `${r.device_used ?? r.device ?? ''} · ${r.precision}` : (r.device_used ?? r.device ?? undefined)}
            />
            <Tile label={t.eta} value={active ? formatShortDuration(r.eta_s) : '—'} sub={`${t.elapsed}: ${formatShortDuration(r.elapsed_s)}`} />
            <Tile label={t.lastTrain} value={formatNum(r.last_train_loss)} sub={`${t.lastVal}: ${formatNum(r.last_val_loss)}`} />
            <Tile
              label={r.best?.monitor.includes('coef_rel') ? t.valCurrent : t.best}
              value={r.best ? (r.best.monitor.includes('coef_rel') ? formatPercent(r.best.score) : formatNum(r.best.score)) : '—'}
              sub={r.best?.step != null ? `${t.step} ${formatInt(r.best.step)}` : undefined}
            />
            <Tile
              label={t.testCurrent}
              testId="tile-test-current"
              value={testCur != null ? formatPercent(testCur) : '—'}
              sub={r.eval?.splits?.test?.rms_db != null ? `${t.rcsError} ${formatNum(r.eval.splits.test.rms_db, 3)} dB` : undefined}
            />
          </div>
        </div>
      </Panel>

      <Panel
        title={t.lossPanel}
        actions={
          <label className="check small">
            <input type="checkbox" checked={logY} onChange={(e) => setLogY(e.target.checked)} />
            {t.logScale}
          </label>
        }
      >
        {!m && metrics.isLoading && <Loading />}
        {m && <RunCharts m={m} logY={logY} />}
      </Panel>

      {(r.eval || r.status === 'evaluating') && (
        <Panel title={t.eval}>{r.eval ? <EvalTable ev={r.eval} /> : <Loading text={t.evalRunning} />}</Panel>
      )}

      <button type="button" className="btn ghost" style={{ alignSelf: 'flex-start' }} aria-expanded={details} onClick={() => setDetails((v) => !v)} data-testid="run-details">
        {details ? '▾' : '▸'} {t.details}
      </button>
      {details && (
        <>
      {rc.data?.autotune && (rc.data.autotune.reasons || rc.data.autotune.values) && (
        <Panel title={t.autotuneRec}>
          <table className="table tr-table-compact">
            <tbody>
              {Object.entries(rc.data.autotune.reasons ?? {}).map(([k, why]) => (
                <tr key={k}>
                  <td className="mono">{k}</td>
                  <td className="mono tr-ellipsis">
                    {formatValue(
                      k === 'runtime.threads'
                        ? rc.data?.autotune?.runtime?.threads
                        : (rc.data?.autotune?.values as Record<string, unknown> | undefined)?.[k],
                    )}
                  </td>
                  <td className="small muted">{bt(why)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
      )}

      <Panel title={t.configView}>
        <div className="stack" style={{ gap: 10 }}>
          <KV
            items={[
              [t.path, <span key="p" className="mono small">{r.path}</span>],
              [t.preset, `${r.preset ?? '—'}${r.variant ? ` · ${r.variant}` : ''}`],
              [t.inModelList, r.in_model_list ? t.yes : t.no],
              ...(r.created ? [[t.created, formatDateTime(new Date(r.created * 1000).toISOString())] as [string, string]] : []),
            ]}
          />
          {rc.data && rc.data.config ? (
            <>
              <div className="small muted">{t.diffVsPreset}</div>
              {rc.data.baseline ? <ConfigDiffTable diff={rc.data.diff} /> : <div className="small faint">—</div>}
              <button type="button" className="btn sm ghost" onClick={() => setShowFull((v) => !v)} style={{ alignSelf: 'flex-start' }}>
                {showFull ? '▾' : '▸'} {t.fullConfig}
              </button>
              {showFull && <pre className="tr-pre mono">{JSON.stringify(rc.data.config, null, 2)}</pre>}
            </>
          ) : (
            rc.isLoading && <Loading />
          )}
        </div>
      </Panel>

      <Panel
        title={t.log}
        actions={
          <button type="button" className="btn sm ghost" onClick={() => setShowLog((v) => !v)}>
            {showLog ? t.hideLog : t.showLog}
          </button>
        }
      >
        {showLog ? (
          log.data?.exists ? (
            <pre className="tr-pre mono tr-log">{log.data.lines.join('\n')}</pre>
          ) : (
            <div className="small faint">—</div>
          )
        ) : (
          <div className="small faint mono" style={{ overflowWrap: 'anywhere' }}>{r.path}/train.log</div>
        )}
      </Panel>
        </>
      )}
    </div>
  );
}
