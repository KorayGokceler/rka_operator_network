import { useEffect, useMemo, useRef } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { useQueryClient } from '@tanstack/react-query';
import { tr } from '../i18n/tr';
import { qk, useDeleteJob, useGeometries, useJob } from '../api/hooks';
import { useJobStream } from '../api/useJobStream';
import { STAGES } from '../lib/jobStream';
import { overallFraction } from '../lib/jobProgress';
import { Empty, KV, Loading, Panel, ProgressBar, StatusBadge } from '../components/ui';
import { PlotlyChart } from '../charts/PlotlyChart';
import { PLOT_COLORS } from '../charts/PlotlyChart';
import { useUi } from '../store/ui';
import { useNow } from '../components/useNow';
import { formatBytes, formatDuration, formatFrequency, formatInt, formatNumber } from '../lib/format';
import { countExcitations } from '../lib/angles';
import type { Data, Layout } from 'plotly.js';
import type { JobStatus } from '../api/types';

const TERMINAL: JobStatus[] = ['completed', 'failed', 'cancelled'];

export default function JobDetailPage() {
  const { id } = useParams();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const theme = useUi((s) => s.theme);
  const jobQ = useJob(id);
  const geoms = useGeometries();
  const del = useDeleteJob();
  const job = jobQ.data;
  const jobStatusRef = useRef<JobStatus | undefined>(undefined);
  jobStatusRef.current = job?.status;
  const { state, connection } = useJobStream(id, () => !TERMINAL.includes(jobStatusRef.current as JobStatus));

  const status: JobStatus | undefined = state.status ?? job?.status;
  const running = status === 'running' || status === 'queued';
  const now = useNow(running, 500);

  // refresh REST snapshot when the stream reports a terminal status
  useEffect(() => {
    if (state.status && TERMINAL.includes(state.status)) {
      void qc.invalidateQueries({ queryKey: qk.job(id ?? '') });
      void qc.invalidateQueries({ queryKey: qk.jobs });
    }
  }, [state.status, id, qc]);

  const nExc = state.nExcitations ?? job?.progress?.n_excitations ?? (job ? countExcitations(job.config.excitation) : 0);
  const restStage = job?.progress?.stage;
  const stage = state.stage ?? (restStage && restStage !== 'queued' && restStage !== 'done' ? restStage : null);
  const stageFrac = state.stage ? state.stageFraction : (job?.progress?.stage_fraction ?? 0);
  const excitation = state.excitation ?? job?.progress?.excitation ?? null;
  const mesh = state.mesh ?? job?.mesh_info ?? null;
  const setup = state.setup ?? job?.setup_info ?? null;
  const error = state.error ?? job?.error ?? null;

  const elapsed = useMemo(() => {
    if (!job?.started_at) return null;
    if (state.result) return state.result.seconds;
    if (job.summary) return job.summary.seconds;
    const start = new Date(job.started_at).getTime();
    const end = job.finished_at ? new Date(job.finished_at).getTime() : now;
    return Math.max(0, (end - start) / 1000);
  }, [job, now, state.result]);

  const chart = useMemo(() => {
    const c = PLOT_COLORS[theme];
    const its = state.history.map((h) => h.it);
    const res = state.history.map((h) => h.res);
    const tol = job?.config.solver.tol;
    const data: Data[] = [
      { x: its, y: res, type: 'scatter', mode: 'lines+markers', name: tr.jobs.residual, line: { color: c.series[0], width: 2 }, marker: { size: 5 } },
    ];
    if (tol && its.length > 0) {
      data.push({
        x: [Math.min(...its), Math.max(...its, 2)],
        y: [tol, tol],
        type: 'scatter',
        mode: 'lines',
        name: 'tol',
        line: { color: c.ref, dash: 'dash', width: 1.5 },
        hoverinfo: 'skip',
      });
    }
    const layout: Partial<Layout> = {
      xaxis: { title: { text: tr.jobs.residualAxisX }, rangemode: 'tozero' },
      yaxis: { title: { text: tr.jobs.residualAxisY }, type: 'log', exponentformat: 'power' },
      showlegend: false,
    };
    return { data, layout };
  }, [state.history, theme, job?.config.solver.tol]);

  if (jobQ.isLoading) return <Loading />;
  if (!job) return <Empty>{tr.jobs.notFound}</Empty>;

  const geometryName = geoms.data?.find((g) => g.id === job.geometry_id)?.name ?? job.geometry_id;
  const doneSet = new Set(state.doneStages);
  const overall = state.stage
    ? overallFraction(stage, stage === 'solve' && nExc ? ((excitation ?? 0) + (state.history.length ? 0.5 : 0)) / nExc : stageFrac, status)
    : status === 'completed'
      ? 1
      : (job.progress?.fraction ?? 0);
  const excFraction = nExc && excitation !== null ? (state.completed.length ? state.completed.length : excitation) / nExc : 0;

  return (
    <>
      <div className="page-title">
        <Link to="/isler" className="muted">
          {tr.jobs.back}
        </Link>
        <h1>{job.name}</h1>
        {status && <StatusBadge status={status} />}
        <span className="pill small" data-testid="ws-state" title="WebSocket">
          <span className={`dot ${connection === 'open' ? 'ok' : connection === 'closed' ? '' : 'warn'}`} />
          {tr.jobs.ws[connection]}
        </span>
        <span className="spacer" />
        {status === 'completed' && (
          <button className="btn primary" onClick={() => navigate(`/sonuclar/${job.id}`)}>
            {tr.jobs.openResults} →
          </button>
        )}
        {running && (
          <button
            className="btn danger"
            onClick={() => {
              if (window.confirm(tr.jobs.cancelConfirm)) del.mutate(job.id);
            }}
          >
            {tr.jobs.cancelJob}
          </button>
        )}
        {!running && (
          <button
            className="btn danger"
            onClick={() => {
              if (window.confirm(tr.jobs.deleteConfirm)) del.mutate(job.id, { onSuccess: () => navigate('/isler') });
            }}
          >
            {tr.jobs.deleteJob}
          </button>
        )}
      </div>

      {error && (
        <div className="alert err" role="alert" style={{ marginBottom: 14 }}>
          <strong>{tr.jobs.error}:</strong> <span>{error}</span>
        </div>
      )}

      <div className="stack">
        <Panel title={tr.jobs.stageStepper}>
          <div className="stack" style={{ gap: 18 }}>
            <div className="stepper" data-testid="stepper">
              {STAGES.map((s, i) => {
                const done = status === 'completed' || doneSet.has(s);
                const active = !done && stage === s && running;
                const failed = status === 'failed' && stage === s;
                return (
                  <div key={s} className={`step ${done ? 'done' : ''} ${active ? 'active' : ''} ${failed ? 'failed' : ''}`} data-stage={s}>
                    <div className="bubble">{done ? '✓' : failed ? '!' : i + 1}</div>
                    <div>{tr.stages[s]}</div>
                  </div>
                );
              })}
            </div>
            <div className="grid-2" style={{ gap: 24 }}>
              <div className="stack" style={{ gap: 6 }}>
                <div className="row small muted">
                  <span>{tr.jobs.stageProgress}{stage ? ` — ${tr.stages[stage]}` : ''}</span>
                  <span className="spacer" />
                  <span className="mono">{Math.round(overall * 100)}%</span>
                </div>
                <ProgressBar fraction={overall} large ok={status === 'completed'} />
                {state.stageMessage && running && <div className="faint small">{state.stageMessage}</div>}
              </div>
              <div className="stack" style={{ gap: 6 }}>
                <div className="row small muted">
                  <span>
                    {tr.jobs.excitation}{' '}
                    <span className="mono" data-testid="exc-counter">
                      {status === 'completed' ? nExc : excitation !== null ? Math.min(excitation + 1, nExc) : 0} / {formatInt(nExc)}
                    </span>
                  </span>
                  <span className="spacer" />
                  <span className="mono">{Math.round(excFraction * 100)}%</span>
                </div>
                <ProgressBar fraction={status === 'completed' ? 1 : excFraction} large ok={status === 'completed'} />
                <div className="row small muted" style={{ gap: 18 }}>
                  <span>
                    {tr.jobs.iteration}: <span className="mono">{state.iteration ?? job.progress?.iteration ?? '—'}</span>
                  </span>
                  <span>
                    {tr.jobs.residual}: <span className="mono">{formatNumber(state.residual ?? job.progress?.residual ?? null, 3)}</span>
                  </span>
                  <span className="spacer" />
                  <span>
                    {tr.jobs.elapsed}: <span className="mono" data-testid="elapsed">{formatDuration(elapsed)}</span>
                  </span>
                </div>
              </div>
            </div>
          </div>
        </Panel>

        <div className="grid-2" style={{ gridTemplateColumns: 'minmax(0, 2fr) minmax(300px, 1fr)', alignItems: 'start' }}>
          <Panel title={tr.jobs.liveResidual}>
            {state.history.length === 0 ? (
              <div className="empty" style={{ minHeight: 300 }}>
                {running ? tr.jobs.waitingSolve : '—'}
              </div>
            ) : (
              <PlotlyChart data={chart.data} layout={chart.layout} height={320} testId="live-residual" />
            )}
          </Panel>
          <div className="stack">
            <Panel title={tr.jobs.meshInfo}>
              {mesh ? (
                <KV
                  items={[
                    [tr.jobs.triangles, formatInt(mesh.n_triangles)],
                    [tr.jobs.unknowns, formatInt(mesh.n_unknowns)],
                    [tr.jobs.closed, mesh.closed ? tr.common.yes : tr.common.no],
                    [tr.jobs.maxEdge, formatNumber(mesh.max_edge_wavelengths, 3)],
                  ]}
                />
              ) : (
                <span className="muted">—</span>
              )}
            </Panel>
            <Panel title={tr.jobs.setupInfo}>
              {setup ? (
                <KV
                  items={[
                    [tr.jobs.method, setup.method === 'mlfma' ? 'MLFMA' : 'MoM'],
                    [tr.jobs.formulation, setup.formulation],
                    ...(setup.levels ? ([[tr.jobs.levels, setup.levels]] as [string, number][]) : []),
                    [tr.jobs.memory, formatBytes(setup.memory_bytes)],
                  ]}
                />
              ) : (
                <span className="muted">—</span>
              )}
            </Panel>
            <Panel title={tr.jobs.config}>
              <KV
                items={[
                  [tr.jobs.geometry, geometryName],
                  [tr.jobs.frequency, formatFrequency(job.config.frequency_hz)],
                  [tr.jobs.mode, job.config.excitation.mode === 'monostatic' ? tr.setup.monostatic : tr.setup.bistatic],
                  [tr.jobs.excitationsCount, formatInt(nExc)],
                  ...(state.result || job.summary
                    ? ([
                        [tr.jobs.totalTime, formatDuration((state.result ?? job.summary)!.seconds)],
                        [tr.jobs.peakMemory, formatBytes((state.result ?? job.summary)!.peak_memory_bytes)],
                      ] as [string, string][])
                    : []),
                ]}
              />
            </Panel>
          </div>
        </div>

        <Panel title={tr.jobs.log}>
          <div className="logbox mono" data-testid="event-log">
            {state.log.length === 0 ? '—' : state.log.slice(-40).map((l, i) => <div key={i}>{l}</div>)}
          </div>
        </Panel>
      </div>
    </>
  );
}
