import { useEffect, useMemo } from 'react';
import { useSearchParams } from 'react-router-dom';
import { useT } from '../i18n';
import { isActive, useRuns, useTrainingOptions, type RunSummary } from '../api/training';
import { formatInt } from '../lib/format';
import { formatShortDuration } from '../lib/training';
import { Empty, Loading, Panel, ProgressBar, Tabs } from '../components/ui';
import { NewRunForm } from '../components/training/NewRunForm';
import { RunDetail, RunStatusBadge } from '../components/training/RunDetail';
import { SystemUsagePanel } from '../components/training/SystemUsage';
import './training.css';

type Tab = 'runs' | 'new';

function RunItem({ r, on, onClick }: { r: RunSummary; on: boolean; onClick: () => void }) {
  const t = useT().training;
  return (
    <button type="button" className={`list-item tr-run-item ${on ? 'on' : ''}`} onClick={onClick} data-testid="run-item">
      <div className="stack" style={{ gap: 4, flex: 1, minWidth: 0 }}>
        <div className="row" style={{ gap: 6 }}>
          <span className="t mono tr-ellipsis">{r.name}</span>
          <span className="spacer" />
          <RunStatusBadge s={r.status} />
        </div>
        {r.total_steps ? <ProgressBar fraction={Math.min(1, r.step / r.total_steps)} ok={r.status === 'finished'} /> : null}
        <div className="small faint tr-ellipsis">
          {formatInt(r.step)}
          {r.total_steps ? ` / ${formatInt(r.total_steps)}` : ''} {t.step.toLowerCase()}
          {r.preset ? ` · ${r.preset}${r.variant ? `/${r.variant}` : ''}` : ''}
          {isActive(r.status) && r.eta_s != null ? ` · ${formatShortDuration(r.eta_s)}` : ''}
          {r.source === 'external' ? ` · ${t.external}` : ''}
        </div>
      </div>
    </button>
  );
}

/** "Model eğitimi": start, watch, stop and resume surrogate training runs; server CPU / GPU usage. */
export default function TrainingPage() {
  const t = useT().training;
  const [params, setParams] = useSearchParams();
  const tab: Tab = params.get('tab') === 'yeni' ? 'new' : 'runs';
  const runId = params.get('run');
  const copyFrom = params.get('kopya');
  const opts = useTrainingOptions();
  const runs = useRuns();
  const list = useMemo(() => runs.data?.runs ?? [], [runs.data]);
  const selected = list.find((r) => r.id === runId) ?? null;

  const go = (p: Record<string, string | null>) => {
    const next = new URLSearchParams();
    for (const [k, v] of Object.entries(p)) if (v) next.set(k, v);
    setParams(next, { replace: false });
  };

  // select the newest run (active ones first) when none is chosen
  useEffect(() => {
    if (tab === 'runs' && !runId && list.length) setParams({ run: list[0].id }, { replace: true });
  }, [tab, runId, list, setParams]);

  return (
    <div className="tr-page">
      <div className="page-title">
        <h1>{t.title}</h1>
        <span className="spacer" />
        <Tabs<Tab>
          value={tab}
          onChange={(v) => go(v === 'new' ? { tab: 'yeni' } : { run: runId })}
          tabs={[
            { value: 'runs', label: `${t.tabRuns}${list.length ? ` (${list.length})` : ''}` },
            { value: 'new', label: t.tabNew },
          ]}
        />
      </div>
      <p className="small muted tr-intro">{t.intro}</p>

      {tab === 'new' ? (
        opts.data ? (
          <NewRunForm
            key={copyFrom ?? 'new'}
            options={opts.data}
            copyFrom={copyFrom}
            onStarted={(id) => go({ run: id })}
          />
        ) : (
          <Loading />
        )
      ) : (
        <div className="tr-runs-grid">
          <div className="stack">
            <Panel
              title={t.runs}
              actions={
                <button type="button" className="btn sm primary" onClick={() => go({ tab: 'yeni' })} data-testid="new-run">
                  + {t.tabNew}
                </button>
              }
            >
              {runs.isLoading && <Loading />}
              {!runs.isLoading && list.length === 0 && <div className="small faint">{t.noRuns}</div>}
              <div className="stack" style={{ gap: 4 }}>
                {list.map((r) => (
                  <RunItem key={r.id} r={r} on={r.id === runId} onClick={() => go({ run: r.id })} />
                ))}
              </div>
              {runs.data && (
                <div className="small faint tr-ellipsis" style={{ marginTop: 10 }} title={runs.data.model_root}>
                  {t.modelRoot}: <span className="mono">{runs.data.model_root}</span>
                </div>
              )}
            </Panel>
            <SystemUsagePanel />
          </div>
          <div className="stack" style={{ minWidth: 0 }}>
            {selected ? (
              <RunDetail key={selected.id} run={selected} onCopy={(id) => go({ tab: 'yeni', kopya: id })} />
            ) : runs.isLoading ? (
              <Loading />
            ) : (
              <Panel>
                <Empty>{list.length ? t.pickRun : t.noRuns}</Empty>
              </Panel>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
