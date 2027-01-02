import { useEffect, useMemo, useRef } from 'react';
import { Link, useParams } from 'react-router-dom';
import { useGo } from '../lib/useGo';
import { useQueryClient } from '@tanstack/react-query';
import { bt, useT } from '../i18n';
import { qk, useDeleteJob, useGeometries, useJob } from '../api/hooks';
import { useJobStream } from '../api/useJobStream';
import { logLine, STAGES } from '../lib/jobStream';
import { overallFraction } from '../lib/jobProgress';
import { Empty, KV, Loading, ProgressBar, StatusBadge } from '../components/ui';
import { Menu, Section, Workspace } from '../components/Shell';
import { notConverged, ResultWarnings } from '../components/ResultWarnings';
import { formatPercent } from '../lib/training';
import { PlotlyChart } from '../charts/PlotlyChart';
import { PLOT_COLORS } from '../charts/PlotlyChart';
import { useUi } from '../store/ui';
import { useNow } from '../components/useNow';
import { formatBytes, formatDuration, formatFrequency, formatInt, formatNumber } from '../lib/format';
import { countExcitations, expandExcitations } from '../lib/angles';
import { isDirectSolver, residualLogRange } from '../lib/convergence';
import { pickAxis } from '../lib/rcsSeries';
import type { Data, Layout } from 'plotly.js';
import type { JobStatus } from '../api/types';

const TERMINAL: JobStatus[] = ['completed', 'failed', 'cancelled'];

export default function JobDetailPage() {
  const i18n = useT();
  const { id } = useParams();
  const navigate = useGo();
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
      { x: its, y: res, type: 'scatter', mode: 'lines+markers', name: i18n.jobs.residual, line: { color: c.series[0], width: 2 }, marker: { size: 5 } },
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
      xaxis: { title: { text: i18n.jobs.residualAxisX }, rangemode: 'tozero' },
      yaxis: { title: { text: i18n.jobs.residualAxisY }, type: 'log', exponentformat: 'power' },
      showlegend: false,
    };
    return { data, layout };
  }, [state.history, theme, job?.config.solver.tol, i18n]);

  const direct =
    !!job &&
    state.history.length <= 1 &&
    isDirectSolver(job, state.completed.map((r) => ({ iterations: r.iterations, residuals: [r.residual] })), setup);

  // direct (LU) solver: no iteration events; plot the residual of each finished excitation vs. incidence angle
  const directChart = useMemo(() => {
    if (!job || !direct) return null;
    const c = PLOT_COLORS[theme];
    const excs = expandExcitations(job.config.excitation);
    const axis = pickAxis(excs.map((e) => e.theta_deg), excs.map((e) => e.phi_deg));
    const data: Data[] = [];
    for (const pol of ['theta', 'phi'] as const) {
      const pts = state.completed
        .map((r) => ({ r, e: excs[r.excitation] }))
        .filter((p) => p.e && p.e.polarization === pol && p.r.residual > 0);
      if (!pts.length) continue;
      data.push({
        x: pts.map((p) => (axis === 'phi' ? p.e.phi_deg : p.e.theta_deg)),
        y: pts.map((p) => p.r.residual),
        type: 'scatter',
        mode: 'markers',
        name: pol === 'theta' ? 'θ' : 'φ',
        marker: { size: 8, color: pol === 'theta' ? c.series[0] : c.series[1], symbol: pol === 'theta' ? 'circle' : 'diamond' },
        hovertemplate: `${i18n.jobs.polTrace(pol === 'theta' ? 'θ' : 'φ')}: %{y:.2e}<extra></extra>`,
      });
    }
    const layout: Partial<Layout> = {
      xaxis: { title: { text: axis === 'phi' ? i18n.results.convergence.axisPhi : i18n.results.convergence.axisAngle } },
      yaxis: {
        title: { text: i18n.jobs.directAxisRes },
        type: 'log',
        exponentformat: 'power',
        automargin: true,
        range: residualLogRange(state.completed.map((r) => r.residual))?.slice(),
      },
      showlegend: true,
      legend: { orientation: 'h', y: -0.25 },
    };
    return { data, layout };
  }, [job, direct, state.completed, theme, i18n]);

  if (jobQ.isLoading) return <Loading />;
  if (!job) return <Empty>{i18n.jobs.notFound}</Empty>;

  const geometryName = geoms.data?.find((g) => g.id === job.geometry_id)?.name ?? job.geometry_id;
  const doneSet = new Set(state.doneStages);
  const overall = state.stage
    ? overallFraction(stage, stage === 'solve' && nExc ? ((excitation ?? 0) + (state.history.length ? 0.5 : 0)) / nExc : stageFrac, status)
    : status === 'completed'
      ? 1
      : (job.progress?.fraction ?? 0);

  const remove = () => {
    if (window.confirm(running ? i18n.jobs.cancelConfirm : i18n.jobs.deleteConfirm)) del.mutate(job.id, running ? undefined : { onSuccess: () => navigate('/isler') });
  };
  const nDone = status === 'completed' ? nExc : excitation !== null ? Math.min(excitation + 1, nExc) : 0;

  const drawer = (
    <>
      <Section id="config" title={i18n.jobs.config} value={`${geometryName} · ${formatFrequency(job.config.frequency_hz)}`}>
              <KV
                items={[
                  [i18n.jobs.geometry, geometryName],
                  [i18n.jobs.frequency, formatFrequency(job.config.frequency_hz)],
                  [i18n.jobs.mode, job.config.excitation.mode === 'monostatic' ? i18n.setup.monostatic : i18n.setup.bistatic],
                  [i18n.jobs.excitationsCount, formatInt(nExc)],
                  ...(state.result || job.summary
                    ? ([
                        [i18n.jobs.totalTime, formatDuration((state.result ?? job.summary)!.seconds)],
                        [i18n.jobs.peakMemory, formatBytes((state.result ?? job.summary)!.peak_memory_bytes)],
                      ] as [string, string][])
                    : []),
                ]}
              />
      </Section>
      <Section id="mesh" title={i18n.jobs.meshInfo} value={mesh ? `N ${formatInt(mesh.n_unknowns)}` : '—'}>
              {mesh ? (
                <KV
                  items={[
                    [i18n.jobs.triangles, formatInt(mesh.n_triangles)],
                    [i18n.jobs.unknowns, formatInt(mesh.n_unknowns)],
                    [i18n.jobs.closed, mesh.closed ? i18n.common.yes : i18n.common.no],
                    [i18n.jobs.maxEdge, formatNumber(mesh.max_edge_wavelengths, 3)],
                  ]}
                />
              ) : (
                <span className="muted">—</span>
              )}
      </Section>
      <Section id="setup" title={i18n.jobs.setupInfo} value={setup ? `${setup.method === 'mlfma' ? 'MLFMA' : 'MoM'} · ${setup.formulation}` : '—'}>
              {setup ? (
                <KV
                  items={[
                    [i18n.jobs.method, setup.method === 'mlfma' ? 'MLFMA' : 'MoM'],
                    [i18n.jobs.formulation, setup.formulation],
                    ...(setup.levels ? ([[i18n.jobs.levels, setup.levels]] as [string, number][]) : []),
                    [i18n.jobs.memory, formatBytes(setup.memory_bytes)],
                  ]}
                />
              ) : (
                <span className="muted">—</span>
              )}
      </Section>
      <Section id="log" title={i18n.jobs.log} value={state.log.length ? String(state.log.length) : '—'}>
        <div className="logbox" data-testid="event-log">
          {state.log.length === 0 ? '—' : state.log.slice(-40).map((l, i) => <div key={i}>{logLine(l)}</div>)}
        </div>
      </Section>
    </>
  );

  return (
    <Workspace
      title={job.name}
      drawer={drawer}
      scroll
      footer={
        status === 'completed' ? (
          <button type="button" className="btn primary block" onClick={() => navigate(`/sonuclar/${job.id}`)}>
            {i18n.jobs.openResults}
          </button>
        ) : running ? (
          <button type="button" className="btn danger block" onClick={remove}>
            {i18n.jobs.cancelJob}
          </button>
        ) : undefined
      }
      top={
        <>
          <Link to="/isler" className="muted">
            ‹ {i18n.jobs.title}
          </Link>
          {status && <StatusBadge status={status} unreliable={notConverged(job)} />}
          <span className="pill" data-testid="ws-state" title="WebSocket" hidden={!running}>
            <span className={`dot ${connection === 'open' ? 'ok' : connection === 'closed' ? '' : 'warn'}`} />
            {i18n.jobs.ws[connection]}
          </span>
          <span className="spacer" />
          {!running && (
            <Menu label={i18n.shell.more} icon="more" closeOnClick>
              <button type="button" className="menu-item danger" onClick={remove}>
                {i18n.jobs.deleteJob}
              </button>
            </Menu>
          )}
        </>
      }
    >
      <div className="stack" style={{ gap: 26 }}>
        {error && (
          <div className="alert err" role="alert">
            <span>
              {i18n.jobs.error}: {bt(error)}
            </span>
          </div>
        )}
        {status === 'completed' && <ResultWarnings warnings={job.warnings} />}
        <div className="stack" style={{ gap: 10 }}>
          <div className="steps" data-testid="stepper">
            {STAGES.map((s) => {
              const done = status === 'completed' || doneSet.has(s);
              const active = !done && stage === s && running;
              const failed = status === 'failed' && stage === s;
              return (
                <div key={s} className={`step ${done ? 'done' : ''} ${active ? 'active' : ''} ${failed ? 'failed' : ''}`} data-stage={s}>
                  {i18n.stages[s]}
                </div>
              );
            })}
          </div>
          <ProgressBar label={i18n.a11y.solve} fraction={overall} large ok={status === 'completed'} />
          <div className="readout muted">
            <span>{formatPercent(Math.round(overall * 100) / 100)}</span>
            <span>
              {i18n.jobs.excitation} <b data-testid="exc-counter">{formatInt(nDone)} / {formatInt(nExc)}</b>
            </span>
            {running && (
              <>
                <span>
                  {i18n.jobs.iteration} <b>{state.iteration ?? job.progress?.iteration ?? '—'}</b>
                </span>
                <span>
                  {i18n.jobs.residual} <b>{formatNumber(state.residual ?? job.progress?.residual ?? null, 3)}</b>
                </span>
              </>
            )}
            <span>
              {i18n.jobs.elapsed} <b data-testid="elapsed">{formatDuration(elapsed)}</b>
            </span>
          </div>
          {state.stageMessage && running && <div className="faint small">{bt(state.stageMessage)}</div>}
        </div>
        <div>
          <h2 style={{ fontSize: 15, marginBottom: 10 }}>{direct ? i18n.jobs.directLiveTitle : i18n.jobs.liveResidual}</h2>
            {direct ? (
              <div className="stack" style={{ gap: 10 }} data-testid="live-direct">
                <div className="muted small">{i18n.jobs.directNote}</div>
                <div className="small muted" data-testid="live-direct-status">
                  {status === 'completed' || state.result
                    ? `${i18n.jobs.directDone}: ${formatInt(nExc)} / ${formatInt(nExc)}`
                    : state.completed.length > 0
                      ? `${i18n.jobs.directSolving}: ${formatInt(state.completed.length)} / ${formatInt(nExc)}`
                      : running
                        ? i18n.jobs.directPrep
                        : '—'}
                </div>
                {directChart && directChart.data.length > 0 && (
                  <PlotlyChart data={directChart.data} layout={directChart.layout} height={260} testId="live-direct-residuals" />
                )}
              </div>
            ) : state.history.length === 0 ? (
              <div className="empty" style={{ minHeight: 300 }}>
                {running ? i18n.jobs.waitingSolve : '—'}
              </div>
            ) : (
              <PlotlyChart data={chart.data} layout={chart.layout} height={320} testId="live-residual" />
            )}
        </div>
      </div>
    </Workspace>
  );
}
