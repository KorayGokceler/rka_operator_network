import { useState } from 'react';
import { Link, Navigate, useParams } from 'react-router-dom';
import { useGo } from '../lib/useGo';
import { useT } from '../i18n';
import { useGeometries, useJob, useJobs } from '../api/hooks';
import { Empty, Loading, Tabs } from '../components/ui';
import { Section, Workspace } from '../components/Shell';
import { ResultWarnings } from '../components/ResultWarnings';
import { ReportMenu } from '../components/ReportMenu';
import { Assumptions } from '../components/ModelNote';
import { JobSummary } from './results/SummaryCard';
import { RcsTab } from './results/RcsTab';
import { CurrentsTab } from './results/CurrentsTab';
import { PatternTab } from './results/PatternTab';
import { ConvergenceTab } from './results/ConvergenceTab';
import type { ResultsFrame } from './results/common';
import { formatFrequency } from '../lib/format';

type TabId = 'rcs' | 'currents' | 'pattern' | 'convergence';

export default function ResultsPage() {
  const { id } = useParams();
  if (!id) return <Navigate to="/isler" replace />;
  return <JobResults key={id} id={id} />;
}

function JobResults({ id }: { id: string }) {
  const i18n = useT();
  const navigate = useGo();
  const jobs = useJobs();
  const jobQ = useJob(id);
  const geoms = useGeometries();
  const [tab, setTab] = useState<TabId>('rcs');
  const [exc, setExc] = useState(0);
  const completed = (jobs.data ?? []).filter((j) => j.status === 'completed');
  const job = jobQ.data;

  if (jobQ.isLoading) return <Loading />;
  if (!job || job.status !== 'completed') {
    return (
      <div className="page">
        <Empty>
          {job ? i18n.results.notCompleted : i18n.jobs.notFound} <Link to={job ? `/isler/${job.id}` : '/isler'}>{job ? i18n.jobs.detail : i18n.jobs.title}</Link>
        </Empty>
      </div>
    );
  }

  const geometry = geoms.data?.find((g) => g.id === job.geometry_id);
  const frame: ResultsFrame = ({ sections, tools, scroll, stage }) => (
    <Workspace
      title={i18n.results.title}
      scroll={scroll}
      notice={<ResultWarnings warnings={job.warnings} className="on-stage" />}
      drawer={
        <>
          <Section id="job" title={i18n.results.job} value={job.name}>
            <div className="stack">
              <select aria-label={i18n.results.pickJob} value={id} onChange={(e) => navigate(`/sonuclar/${e.target.value}`)}>
                {!completed.some((j) => j.id === id) && <option value={id}>{job.name}</option>}
                {completed.map((j) => (
                  <option key={j.id} value={j.id}>
                    {j.name}
                  </option>
                ))}
              </select>
              <JobSummary job={job} />
              <Link to={`/isler/${job.id}`}>{i18n.jobs.detail}</Link>
            </div>
          </Section>
          {sections}
          <Assumptions />
        </>
      }
      top={
        <>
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
          <span className="spacer" />
          <span className="small muted stage-fact">
            {job.name.includes(formatFrequency(job.config.frequency_hz)) ? job.name : `${job.name} · ${formatFrequency(job.config.frequency_hz)}`}
          </span>
          <ReportMenu target={{ kind: 'jobs', jobs: [job.id] }} />
          {tools}
        </>
      }
    >
      {stage}
    </Workspace>
  );
  const props = { job, geometry, exc, setExc, frame };
  if (tab === 'currents') return <CurrentsTab {...props} />;
  if (tab === 'pattern') return <PatternTab {...props} />;
  if (tab === 'convergence') return <ConvergenceTab {...props} />;
  return <RcsTab {...props} />;
}
