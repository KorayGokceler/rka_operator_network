import { bt, useT } from '../i18n';
import { useEstimate } from '../api/hooks';
import { FreqInput, KV, Loading, Panel } from './ui';
import { formatBytes, formatInt, formatLength, formatNumber } from '../lib/format';


export function EstimateBody({ geometryId, frequencyHz }: { geometryId: string; frequencyHz: number }) {
  const i18n = useT();
  const est = useEstimate(geometryId, frequencyHz);
  if (est.isLoading) return <Loading />;
  if (!est.data) return <div className="muted">—</div>;
  const e = est.data;
  return (
    <div className="stack" style={{ gap: 10 }} data-testid="estimate">
      <div className={`alert ${e.mesh_ok ? 'ok' : 'err'}`} data-testid="mesh-ok" style={{ alignItems: 'center', fontWeight: 600 }}>
        <span className={`dot ${e.mesh_ok ? 'ok' : 'err'}`} style={{ marginTop: 5 }} />
        {e.mesh_ok ? i18n.geometry.estimate.ok : i18n.geometry.estimate.coarse}
      </div>
      <KV
        items={[
          [i18n.geometry.estimate.wavelength, formatLength(e.wavelength_m)],
          [i18n.geometry.estimate.maxEdge, `${formatNumber(e.max_edge_wavelengths, 3)} ${i18n.geometry.estimate.maxEdgeUnit}`],
          [i18n.geometry.estimate.unknowns, formatInt(e.n_unknowns)],
          [i18n.geometry.estimate.method, e.recommended_method === 'mlfma' ? 'MLFMA' : 'MoM'],
          [i18n.geometry.estimate.memory, formatBytes(e.estimated_memory_bytes)],
        ]}
      />
      {e.warnings.length > 0 && (
        <div className="stack" style={{ gap: 6 }}>
          {e.warnings.map((w, i) => (
            <div key={i} className="alert">
              <span>⚠</span>
              <span>{bt(w)}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function EstimatePanel(props: { geometryId: string; frequencyHz: number; onFrequency?: (hz: number) => void }) {
  const i18n = useT();
  return (
    <Panel title={i18n.geometry.estimate.title}>
      <div className="stack" style={{ gap: 12 }}>
        {props.onFrequency && (
          <label className="field">
            <span className="lbl">{i18n.geometry.estimate.frequency}</span>
            <FreqInput valueHz={props.frequencyHz} onChange={props.onFrequency} />
          </label>
        )}
        <EstimateBody geometryId={props.geometryId} frequencyHz={props.frequencyHz} />
      </div>
    </Panel>
  );
}
