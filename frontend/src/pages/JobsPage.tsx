import { useNavigate } from 'react-router-dom';
import { tr } from '../i18n/tr';
import { useDeleteJob, useGeometries, useJobs } from '../api/hooks';
import { Empty, Loading, Panel, ProgressBar, StatusBadge } from '../components/ui';
import { formatDateTime, formatDuration, formatFrequency } from '../lib/format';
import { jobFraction, jobSeconds } from '../lib/jobProgress';
import { useNow } from '../components/useNow';

export default function JobsPage() {
  const navigate = useNavigate();
  const jobs = useJobs();
  const geoms = useGeometries();
  const del = useDeleteJob();
  const active = !!jobs.data?.some((j) => j.status === 'running' || j.status === 'queued');
  const now = useNow(active, 1000);
  const gname = (id: string) => geoms.data?.find((g) => g.id === id)?.name ?? id;

  return (
    <>
      <div className="page-title">
        <h1>{tr.jobs.title}</h1>
        <span className="spacer" />
        <button className="btn primary" onClick={() => navigate('/analiz')}>
          + {tr.jobs.newJob}
        </button>
      </div>
      <Panel noBody>
        {jobs.isLoading && <Loading />}
        {jobs.data && jobs.data.length === 0 && <Empty>{tr.jobs.empty}</Empty>}
        {jobs.data && jobs.data.length > 0 && (
          <div style={{ overflowX: 'auto' }}>
            <table className="table" data-testid="jobs-table">
              <thead>
                <tr>
                  <th>{tr.jobs.name}</th>
                  <th>{tr.jobs.geometry}</th>
                  <th>{tr.jobs.frequency}</th>
                  <th>{tr.jobs.status}</th>
                  <th style={{ width: 200 }}>{tr.jobs.progress}</th>
                  <th>{tr.jobs.created}</th>
                  <th>{tr.jobs.duration}</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {jobs.data.map((j) => {
                  const running = j.status === 'running' || j.status === 'queued';
                  const frac = jobFraction(j);
                  return (
                    <tr
                      key={j.id}
                      onClick={() => navigate(j.status === 'completed' ? `/sonuclar/${j.id}` : `/isler/${j.id}`)}
                      data-testid="job-row"
                    >
                      <td>
                        <div style={{ fontWeight: 600 }}>{j.name}</div>
                        <div className="faint small mono">{j.id}</div>
                      </td>
                      <td>{gname(j.geometry_id)}</td>
                      <td className="mono">{formatFrequency(j.config.frequency_hz)}</td>
                      <td>
                        <StatusBadge status={j.status} />
                      </td>
                      <td>
                        <div className="row" style={{ gap: 8 }}>
                          <div style={{ flex: 1 }}>
                            <ProgressBar fraction={frac} ok={j.status === 'completed'} />
                          </div>
                          <span className="mono small muted" style={{ width: 38, textAlign: 'right' }}>
                            {Math.round(frac * 100)}%
                          </span>
                        </div>
                      </td>
                      <td className="muted">{formatDateTime(j.created_at)}</td>
                      <td className="mono">{formatDuration(jobSeconds(j, now))}</td>
                      <td onClick={(e) => e.stopPropagation()} style={{ whiteSpace: 'nowrap', textAlign: 'right' }}>
                        <button className="btn sm" onClick={() => navigate(`/isler/${j.id}`)}>
                          {tr.jobs.detail}
                        </button>{' '}
                        <button
                          className="btn sm danger"
                          disabled={del.isPending}
                          onClick={() => {
                            if (window.confirm(running ? tr.jobs.cancelConfirm : tr.jobs.deleteConfirm)) del.mutate(j.id);
                          }}
                        >
                          {running ? tr.jobs.cancelJob : tr.jobs.deleteJob}
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
    </>
  );
}
