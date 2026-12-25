import { useEffect, useMemo } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import { bt, useT } from '../i18n';
import { useDeleteGeometry, useGeometries } from '../api/hooks';
import type { Geometry } from '../api/types';
import { geometryFrequency, usePrefs, useUi } from '../store/ui';
import { Empty, KV, Loading, Panel, Tabs } from '../components/ui';
import { GeometryViewer } from '../components/GeometryViewer';
import { EstimatePanel } from '../components/EstimatePanel';
import { CadReportPanel } from '../components/CadReportPanel';
import { CreateGeometryForm, UploadGeometryForm } from '../components/GeometryForms';
import { GeometryNotReady, GeometryProgressInfo, GeometryStatusBadge, RemeshForm } from '../components/GeometryStatus';
import { canRemesh, isProcessing, isReady } from '../lib/geometry';
import { formatDateTime, formatInt, formatLength } from '../lib/format';
import { useState } from 'react';

function StatsPanel({ g }: { g: Geometry }) {
  const i18n = useT();
  const s = i18n.geometry.stats;
  return (
    <Panel title={s.title}>
      <KV
        items={[
          [s.vertices, formatInt(g.n_vertices)],
          [s.triangles, formatInt(g.n_triangles)],
          [s.edges, formatInt(g.n_edges)],
          [s.unknowns, formatInt(g.closed ? Math.round(1.5 * g.n_triangles) : g.n_edges)],
          [
            s.surface,
            <span key="c" className={`badge ${g.closed ? 'ok' : 'warn'}`}>
              {g.closed ? s.closed : s.open}
            </span>,
          ],
          [s.maxEdge, formatLength(g.max_edge_m)],
          [s.meanEdge, formatLength(g.mean_edge_m)],
          [
            s.bbox,
            <span key="b" className="mono" style={{ whiteSpace: 'nowrap' }}>
              {(g.bbox_max[0] - g.bbox_min[0]).toFixed(2)} × {(g.bbox_max[1] - g.bbox_min[1]).toFixed(2)} ×{' '}
              {(g.bbox_max[2] - g.bbox_min[2]).toFixed(2)} m
            </span>,
          ],
          [s.source, g.source === 'generated' ? s.generated : s.uploaded],
          [s.created, formatDateTime(g.created_at)],
        ]}
      />
    </Panel>
  );
}

export default function GeometryPage() {
  const i18n = useT();
  const params = useParams();
  const navigate = useNavigate();
  const geoms = useGeometries();
  const del = useDeleteGeometry();
  const prefs = usePrefs();
  const { geometryId, setGeometryId, setGeometryFreq } = prefs;
  const pushToast = useUi((s) => s.pushToast);
  const [addTab, setAddTab] = useState<'create' | 'upload'>('create');
  // frequencies typed into the estimate panel this session (win over the generation frequency)
  const [freqEdits, setFreqEdits] = useState<Record<string, number>>({});

  const selectedId = params.id ?? geometryId;
  const list = useMemo(() => geoms.data ?? [], [geoms.data]);
  const selected = list.find((g) => g.id === selectedId) ?? null;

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

  return (
    <>
      <div className="page-title">
        <h1>{i18n.geometry.title}</h1>
      </div>
      <div className="grid-geometry">
        <div className="stack">
          <Panel title={i18n.geometry.list} noBody>
            <div className="panel-body tight" style={{ maxHeight: 280, overflow: 'auto' }}>
              {geoms.isLoading && <Loading />}
              {geoms.data && list.length === 0 && <Empty>{i18n.geometry.empty}</Empty>}
              {list.map((g) => (
                <button
                  key={g.id}
                  className={`list-item ${g.id === selected?.id ? 'on' : ''}`}
                  onClick={() => select(g)}
                  data-testid="geometry-item"
                >
                  <div style={{ minWidth: 0, flex: 1 }}>
                    <div className="t">{g.name}</div>
                    {isReady(g) ? (
                      <div className="faint small mono">
                        {formatInt(g.n_triangles)} {i18n.geometry.triangles} ·{' '}
                        {g.closed ? i18n.geometry.stats.closed : i18n.geometry.stats.open}
                      </div>
                    ) : isProcessing(g) ? (
                      <div className="stack" style={{ gap: 4, marginTop: 2 }}>
                        <GeometryStatusBadge geometry={g} />
                        <GeometryProgressInfo geometry={g} compact />
                      </div>
                    ) : (
                      <div className="stack" style={{ gap: 4, marginTop: 2 }}>
                        <GeometryStatusBadge geometry={g} />
                        <div className="faint small" title={bt(g.error) ?? undefined}>
                          {bt(g.error)}
                        </div>
                      </div>
                    )}
                  </div>
                  <span
                    role="button"
                    tabIndex={0}
                    className="btn sm ghost danger"
                    aria-label={i18n.geometry.delete}
                    title={i18n.geometry.delete}
                    onClick={(e) => {
                      e.stopPropagation();
                      if (window.confirm(i18n.common.confirmDelete)) {
                        del.mutate(g.id, { onSuccess: () => pushToast('success', i18n.geometry.deleted(g.name)) });
                      }
                    }}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') (e.currentTarget as HTMLElement).click();
                    }}
                  >
                    ✕
                  </span>
                </button>
              ))}
            </div>
          </Panel>
          <Panel>
            <Tabs
              value={addTab}
              onChange={setAddTab}
              tabs={[
                { value: 'create', label: i18n.geometry.create },
                { value: 'upload', label: i18n.geometry.uploadTitle },
              ]}
            />
            {addTab === 'create' ? (
              <CreateGeometryForm onCreated={select} />
            ) : (
              <UploadGeometryForm onCreated={select} />
            )}
          </Panel>
        </div>

        <div className="stack">
          {selected && !isReady(selected) ? (
            <Panel title={selected.name}>
              <GeometryNotReady geometry={selected} />
            </Panel>
          ) : selected ? (
            <GeometryViewer key={selected.id} geometry={selected} />
          ) : (
            <Panel>
              <Empty>{i18n.geometry.selectHint}</Empty>
            </Panel>
          )}
        </div>

        <div className="stack col-right">
          {selected && (
            <>
              {isReady(selected) && <StatsPanel g={selected} />}
              {selected.cad_report && isReady(selected) && <CadReportPanel report={selected.cad_report} />}
              {canRemesh(selected) && (
                <Panel title={i18n.geometry.remesh.title}>
                  <RemeshForm key={selected.id} geometry={selected} />
                </Panel>
              )}
              {isReady(selected) && (
                <>
                  <EstimatePanel
                    geometryId={selected.id}
                    frequencyHz={freqEdits[selected.id] ?? geometryFrequency(prefs, selected.id, selected)}
                    onFrequency={(hz) => {
                      setFreqEdits((m) => ({ ...m, [selected.id]: hz }));
                      setGeometryFreq(selected.id, hz);
                    }}
                  />
                  <button className="btn primary" onClick={() => navigate('/analiz')}>
                    {i18n.geometry.useInJob} →
                  </button>
                </>
              )}
            </>
          )}
        </div>
      </div>
    </>
  );
}
