import { useNavigate } from 'react-router-dom';
import { useT } from '../i18n';
import { useDeleteJob, useGeometries, useJobs } from '../api/hooks';
import { Empty, Loading, Panel, ProgressBar, StatusBadge } from '../components/ui';
import { formatDateTime, formatDuration, formatFrequency } from '../lib/format';
import { jobFraction, jobSeconds } from '../lib/jobProgress';
import { useNow } from '../components/useNow';

export default function JobsPage() {
  const i18n = useT();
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
        <h1>{i18n.jobs.title}</h1>
        <span className="spacer" />
        <button className="btn primary" onClick={() => navigate('/analiz')}>
          + {i18n.jobs.newJob}
        </button>
      </div>
      <Panel noBody>
        {jobs.isLoading && <Loading />}
        {jobs.data && jobs.data.length === 0 && <Empty>{i18n.jobs.empty}</Empty>}
        {jobs.data && jobs.data.length > 0 && (
          <div style={{ overflowX: 'auto' }}>
            <table className="table" data-testid="jobs-table">
              <thead>
                <tr>
                  <th>{i18n.jobs.name}</th>
                  <th>{i18n.jobs.geometry}</th>
                  <th>{i18n.jobs.frequency}</th>
                  <th>{i18n.jobs.status}</th>
                  <th style={{ width: 200 }}>{i18n.jobs.progress}</th>
                  <th>{i18n.jobs.created}</th>
                  <th>{i18n.jobs.duration}</th>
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
                          {i18n.jobs.detail}
                        </button>{' '}
                        <button
                          className="btn sm danger"
                          disabled={del.isPending}
                          onClick={() => {
                            if (window.confirm(running ? i18n.jobs.cancelConfirm : i18n.jobs.deleteConfirm)) del.mutate(j.id);
                          }}
                        >
                          {running ? i18n.jobs.cancelJob : i18n.jobs.deleteJob}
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
