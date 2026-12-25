import { useState } from 'react';
import { Link, Navigate, useNavigate, useParams } from 'react-router-dom';
import { useT } from '../i18n';
import { useGeometries, useJob, useJobs } from '../api/hooks';
import { Empty, Loading, Panel, Tabs } from '../components/ui';
import { SummaryCard } from './results/SummaryCard';
import { RcsTab } from './results/RcsTab';
import { CurrentsTab } from './results/CurrentsTab';
import { PatternTab } from './results/PatternTab';
import { ConvergenceTab } from './results/ConvergenceTab';

type TabId = 'rcs' | 'currents' | 'pattern' | 'convergence';

export default function ResultsPage() {
  const i18n = useT();
  const { id } = useParams();
  const navigate = useNavigate();
  const jobs = useJobs();
  const jobQ = useJob(id);
  const geoms = useGeometries();
  const [tab, setTab] = useState<TabId>('rcs');

  const completed = (jobs.data ?? []).filter((j) => j.status === 'completed');

  if (!id) {
    if (jobs.isLoading) return <Loading />;
    if (completed.length > 0) return <Navigate to={`/sonuclar/${completed[0].id}`} replace />;
    return (
      <Panel>
        <Empty>{i18n.results.noCompleted}</Empty>
      </Panel>
    );
  }

  const job = jobQ.data;
  const geometry = geoms.data?.find((g) => g.id === job?.geometry_id);

  return (
    <>
      <div className="page-title">
        <h1>{i18n.results.title}</h1>
        <select
          aria-label={i18n.results.pickJob}
          value={id}
          onChange={(e) => navigate(`/sonuclar/${e.target.value}`)}
          style={{ width: 'auto', minWidth: 260 }}
        >
          {!completed.some((j) => j.id === id) && <option value={id}>{job?.name ?? id}</option>}
          {completed.map((j) => (
            <option key={j.id} value={j.id}>
              {j.name}
            </option>
          ))}
        </select>
      </div>
      {jobQ.isLoading && <Loading />}
      {job && job.status !== 'completed' && (
        <Panel>
          <Empty>
            {i18n.results.notCompleted} <Link to={`/isler/${job.id}`}>{i18n.jobs.detail} →</Link>
          </Empty>
        </Panel>
      )}
      {job && job.status === 'completed' && (
        <div className="grid-results">
          <div className="stack">
            <SummaryCard job={job} />
          </div>
          <div style={{ minWidth: 0 }}>
            <Tabs<TabId>
              value={tab}
              onChange={setTab}
              tabs={[
                { value: 'rcs', label: i18n.results.tabs.rcs },
                { value: 'currents', label: i18n.results.tabs.currents },
                { value: 'pattern', label: i18n.results.tabs.pattern },
                { value: 'convergence', label: i18n.results.tabs.convergence },
              ]}
            />
            {tab === 'rcs' && <RcsTab key={job.id} job={job} geometry={geometry} />}
            {tab === 'currents' && <CurrentsTab key={job.id} job={job} geometry={geometry} />}
            {tab === 'pattern' && <PatternTab key={job.id} job={job} geometry={geometry} />}
            {tab === 'convergence' && <ConvergenceTab key={job.id} job={job} geometry={geometry} />}
          </div>
        </div>
      )}
    </>
  );
}
