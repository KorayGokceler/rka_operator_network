import { Link } from 'react-router-dom';
import { useGo } from '../lib/useGo';
import { useT } from '../i18n';
import { useDeleteJob, useGeometries, useJobs } from '../api/hooks';
import { notConverged } from '../components/ResultWarnings';
import { Empty, Loading, ProgressBar, StatusBadge } from '../components/ui';
import { Icon } from '../components/Shell';
import { formatDateTime, formatDuration, formatFrequency } from '../lib/format';
import { formatPercent } from '../lib/training';
import { jobFraction, jobSeconds } from '../lib/jobProgress';
import { useNow } from '../components/useNow';

export default function JobsPage() {
  const i18n = useT();
  const navigate = useGo();
  const jobs = useJobs();
  const geoms = useGeometries();
  const del = useDeleteJob();
  const active = !!jobs.data?.some((j) => j.status === 'running' || j.status === 'queued');
  const now = useNow(active, 1000);
  const gname = (id: string) => geoms.data?.find((g) => g.id === id)?.name ?? id;

  return (
    <div className="page">
      <div className="page-title">
        <h1>{i18n.jobs.title}</h1>
      </div>
      {jobs.isLoading && <Loading />}
      {jobs.data && jobs.data.length === 0 && (
        <Empty>
          <div style={{ marginBottom: 14 }}>{i18n.jobs.empty}</div>
          <button type="button" className="btn primary" onClick={() => navigate('/analiz')}>
            {i18n.jobs.newJob}
          </button>
        </Empty>
      )}
      {jobs.data && jobs.data.length > 0 && (
        <div style={{ overflowX: 'auto' }}>
          <table className="table" data-testid="jobs-table">
            <thead>
              <tr>
                <th>{i18n.jobs.name}</th>
                <th>{i18n.jobs.geometry}</th>
                <th className="num">{i18n.jobs.frequency}</th>
                <th>{i18n.jobs.status}</th>
                <th>{i18n.jobs.created}</th>
                <th className="num">{i18n.jobs.duration}</th>
                <th aria-label={i18n.shell.more} />
              </tr>
            </thead>
            <tbody>
              {jobs.data.map((j) => {
                const running = j.status === 'running' || j.status === 'queued';
                const frac = jobFraction(j);
                const to = j.status === 'completed' ? `/sonuclar/${j.id}` : `/isler/${j.id}`;
                return (
                  <tr key={j.id} onClick={() => navigate(to)} data-testid="job-row">
                    <td title={j.id}>
                      <Link to={to} className="row-link" onClick={(e) => e.stopPropagation()}>
                        {j.name}
                      </Link>
                    </td>
                    <td className="muted">{gname(j.geometry_id)}</td>
                    <td className="num">{formatFrequency(j.config.frequency_hz)}</td>
                    <td style={{ minWidth: 150 }}>
                      <StatusBadge status={j.status} unreliable={notConverged(j)} />{' '}
                      {!!j.warnings?.length && (
                        <span className="pill warn-text" data-testid="job-warnings">
                          {i18n.results.warnings.count(j.warnings.length)}
                        </span>
                      )}
                      {running && (
                        <>
                          <span className="muted"> {formatPercent(Math.round(frac * 100) / 100)}</span>
                          <ProgressBar label={i18n.a11y.solve} fraction={frac} />
                        </>
                      )}
                    </td>
                    <td className="muted">{formatDateTime(j.created_at)}</td>
                    <td className="num">{formatDuration(jobSeconds(j, now))}</td>
                    <td onClick={(e) => e.stopPropagation()} className="num" style={{ width: 44, paddingRight: 0 }}>
                      <button
                        type="button"
                        className="icon-btn reveal"
                        disabled={del.isPending}
                        aria-label={`${running ? i18n.jobs.cancelJob : i18n.jobs.deleteJob}: ${j.name}`}
                        title={running ? i18n.jobs.cancelJob : i18n.jobs.deleteJob}
                        onClick={() => {
                          if (window.confirm(running ? i18n.jobs.cancelConfirm : i18n.jobs.deleteConfirm)) del.mutate(j.id);
                        }}
                      >
                        <Icon name="close" size={14} />
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
