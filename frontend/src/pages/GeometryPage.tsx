import { useEffect, useMemo, useState } from 'react';
import { useParams } from 'react-router-dom';
import { useGo } from '../lib/useGo';
import { bt, useT } from '../i18n';
import { useDeleteGeometry, useEstimate, useGeometries, useJobs } from '../api/hooks';
import type { Geometry } from '../api/types';
import { geometryFrequency, usePrefs, useUi } from '../store/ui';
import { Empty, KV, Loading } from '../components/ui';
import { Icon, Section, Workspace } from '../components/Shell';
import { GeometryViewer } from '../components/GeometryViewer';
import { EstimatePanel } from '../components/EstimatePanel';
import { CadReportPanel } from '../components/CadReportPanel';
import { CreateGeometryForm, UploadGeometryForm } from '../components/GeometryForms';
import { GeometryNotReady, GeometryProgressInfo, GeometryStatusBadge, RemeshForm } from '../components/GeometryStatus';
import { canRemesh, isProcessing, isReady } from '../lib/geometry';
import { formatDateTime, formatFrequency, formatInt, formatLength } from '../lib/format';

function Stats({ g }: { g: Geometry }) {
  const s = useT().geometry.stats;
  return (
    <KV
      items={[
        [s.vertices, formatInt(g.n_vertices)],
        [s.triangles, formatInt(g.n_triangles)],
        [s.edges, formatInt(g.n_edges)],
        [s.unknowns, formatInt(g.closed ? Math.round(1.5 * g.n_triangles) : g.n_edges)],
        [s.surface, g.closed ? s.closed : s.open],
        [s.maxEdge, formatLength(g.max_edge_m)],
        [s.meanEdge, formatLength(g.mean_edge_m)],
        [s.source, g.source === 'generated' ? s.generated : s.uploaded],
        [s.created, formatDateTime(g.created_at)],
      ]}
    />
  );
}

/** Section title line of the mesh check: "2 GHz · Ağ uygun". */
function useMeshVerdict(g: Geometry | null, hz: number) {
  const e = useT().geometry.estimate;
  const est = useEstimate(g && isReady(g) ? g.id : undefined, hz);
  return { text: est.data ? `${formatFrequency(hz)} · ${est.data.mesh_ok ? e.ok : e.coarse}` : formatFrequency(hz), coarse: est.data ? !est.data.mesh_ok : false };
}

export default function GeometryPage() {
  const i18n = useT();
  const T = i18n.geometry;
  const params = useParams();
  const navigate = useGo();
  const geoms = useGeometries();
  const del = useDeleteGeometry();
  const prefs = usePrefs();
  const { geometryId, setGeometryId, setGeometryFreq } = prefs;
  const pushToast = useUi((s) => s.pushToast);
  const [section, setSection] = useState<string | null>('list');
  // frequencies typed into the estimate this session (win over the generation frequency)
  const [freqEdits, setFreqEdits] = useState<Record<string, number>>({});

  const selectedId = params.id ?? geometryId;
  const list = useMemo(() => geoms.data ?? [], [geoms.data]);
  const selected = list.find((g) => g.id === selectedId) ?? null;
  const ready = !!selected && isReady(selected);
  // the mesh check starts at the frequency of the last analysis of this geometry
  const jobs = useJobs();
  const lastSolved = useMemo(
    () => (jobs.data ?? []).filter((j) => j.geometry_id === selectedId).sort((a, b) => b.created_at.localeCompare(a.created_at))[0]?.config.frequency_hz,
    [jobs.data, selectedId],
  );
  const hz = selected ? (freqEdits[selected.id] ?? lastSolved ?? geometryFrequency(prefs, selected.id, selected)) : prefs.frequencyHz;
  const verdict = useMeshVerdict(selected, hz);

  // default selection: first geometry
  useEffect(() => {
    if (!geoms.data) return;
    if (!selected && list.length > 0 && !params.id) setGeometryId(list[0].id);
    if (!selected && list.length === 0) setGeometryId(null);
  }, [geoms.data, selected, list, params.id, setGeometryId]);

  const select = (g: Geometry) => {
    setGeometryId(g.id);
    if (params.id) navigate(`/geometri/${g.id}`);
  };
  const added = (g: Geometry) => {
    select(g);
    setSection('list');
  };
  const remove = (g: Geometry) => {
    if (window.confirm(i18n.common.confirmDelete)) del.mutate(g.id, { onSuccess: () => pushToast('success', T.deleted(g.name)) });
  };

  const drawer = (
    <>
      <Section id="list" title={T.list} value={selected?.name ?? '—'}>
        {geoms.isLoading && <Loading />}
        {geoms.data && list.length === 0 && <div className="muted small">{T.empty}</div>}
        {list.map((g) => (
          <div key={g.id} className={`list-item ${g.id === selected?.id ? 'on' : ''}`}>
            <button
              type="button"
              className="list-pick"
              aria-current={g.id === selected?.id}
              onClick={() => select(g)}
              data-testid="geometry-item"
            >
              <span className="t">{g.name}</span>
              {!isReady(g) && <GeometryStatusBadge geometry={g} />}
              {isProcessing(g) && <GeometryProgressInfo geometry={g} compact />}
              {!isReady(g) && !isProcessing(g) && <span className="faint small">{bt(g.error)}</span>}
            </button>
            <button type="button" className="icon-btn reveal" aria-label={`${T.delete}: ${g.name}`} title={T.delete} onClick={() => remove(g)}>
              <Icon name="close" size={14} />
            </button>
          </div>
        ))}
      </Section>
      <Section id="create" title={T.create}>
        <CreateGeometryForm onCreated={added} />
      </Section>
      <Section id="upload" title={T.uploadTitle}>
        <UploadGeometryForm onCreated={added} />
      </Section>
      {selected && ready && (
        <Section id="estimate" title={T.estimate.title} value={verdict.text} warn={verdict.coarse}>
          <EstimatePanel
            geometryId={selected.id}
            frequencyHz={hz}
            onFrequency={(f) => {
              setFreqEdits((m) => ({ ...m, [selected.id]: f }));
              setGeometryFreq(selected.id, f);
            }}
          />
        </Section>
      )}
      {selected && canRemesh(selected) && (
        <Section id="remesh" title={T.remesh.title} value={ready ? formatLength(selected.mean_edge_m) : undefined}>
          <RemeshForm key={selected.id} geometry={selected} />
        </Section>
      )}
      {selected && ready && (
        <Section id="stats" title={T.stats.title} value={selected.closed ? T.stats.closed : T.stats.open}>
          <Stats g={selected} />
        </Section>
      )}
      {selected?.cad_report && ready && (
        <Section id="cad" title={T.cad.title} value={selected.cad_report.format}>
          <CadReportPanel report={selected.cad_report} />
        </Section>
      )}
    </>
  );

  return (
    <Workspace
      title={T.title}
      drawer={drawer}
      section={section}
      onSection={setSection}
      footer={
        <button type="button" className="btn primary block" disabled={!ready} onClick={() => navigate('/analiz')}>
          {T.useInJob}
        </button>
      }
    >
      {selected && ready ? (
        <GeometryViewer key={selected.id} geometry={selected} />
      ) : (
        <div className="stage-center">
          {selected ? (
            <div style={{ width: 'min(360px, 80%)' }}>
              <h2 style={{ marginBottom: 12 }}>{selected.name}</h2>
              <GeometryNotReady geometry={selected} />
            </div>
          ) : geoms.isLoading ? (
            <Loading />
          ) : (
            <>
              <Empty>{list.length ? T.selectHint : T.emptyStage}</Empty>
              {!list.length && (
                <button type="button" className="btn primary" onClick={() => setSection('create')}>
                  {T.create}
                </button>
              )}
            </>
          )}
        </div>
      )}
    </Workspace>
  );
}
