import { useState } from 'react';
import { bt, useT } from '../i18n';
import { useRemeshGeometry } from '../api/hooks';
import type { Geometry, RemeshRequest } from '../api/types';
import { isFailed, isProcessing, progressFraction, stageText } from '../lib/geometry';
import { usePrefs, useUi } from '../store/ui';
import { Field, FreqInput, NumInput, ProgressBar, Toggle } from './ui';

/** "İşleniyor…" / "Başarısız" badge; renders nothing for ready geometries. */
export function GeometryStatusBadge({ geometry }: { geometry: Geometry }) {
  const i18n = useT();
  if (isProcessing(geometry)) {
    return (
      <span className="badge running" data-testid="geometry-processing-badge">
        <span className="dot" />
        {i18n.geometry.processing}
      </span>
    );
  }
  if (isFailed(geometry)) {
    return (
      <span className="badge failed" data-testid="geometry-failed-badge">
        {i18n.geometry.failed}
      </span>
    );
  }
  return null;
}

/** Stage text + progress bar of a geometry being processed (compact form for list rows). */
export function GeometryProgressInfo({ geometry, compact }: { geometry: Geometry; compact?: boolean }) {
  useT(); // stageText / bt follow the language
  const p = geometry.progress;
  const text = p?.message && !compact ? `${stageText(p)} — ${bt(p.message)}` : stageText(p);
  return (
    <div className="stack" style={{ gap: 4 }} data-testid="geometry-progress">
      <ProgressBar fraction={progressFraction(p)} />
      <div className="faint small" data-testid="geometry-stage">
        {text} · {Math.round(progressFraction(p) * 100)}%
      </div>
    </div>
  );
}

/** Right-column panel body for a processing / failed geometry (the mesh is not available yet). */
export function GeometryNotReady({ geometry }: { geometry: Geometry }) {
  const i18n = useT();
  if (isFailed(geometry)) {
    return (
      <div className="alert err" role="alert" data-testid="geometry-error">
        <span>⚠</span>
        <span>
          {i18n.geometry.failedHint}: {bt(geometry.error) ?? i18n.common.unknown}
        </span>
      </div>
    );
  }
  return (
    <div className="stack" style={{ gap: 10 }}>
      <GeometryProgressInfo geometry={geometry} />
      <div className="faint small">{i18n.geometry.processingHint}</div>
    </div>
  );
}

/** Re-mesh a CAD / generated geometry at a new size without re-uploading it. */
export function RemeshForm({ geometry, onStarted }: { geometry: Geometry; onStarted?: () => void }) {
  const i18n = useT();
  const remesh = useRemeshGeometry();
  const setGeometryFreq = usePrefs((s) => s.setGeometryFreq);
  const pushToast = useUi((s) => s.pushToast);
  const [mode, setMode] = useState<'edge' | 'freq'>(geometry.mesh_frequency_hz ? 'freq' : 'edge');
  const [edge, setEdge] = useState(geometry.edge_length_m ?? (geometry.mean_edge_m > 0 ? Number(geometry.mean_edge_m.toPrecision(3)) : 0.1));
  const [freq, setFreq] = useState(geometry.mesh_frequency_hz ?? 3e8);
  const [epw, setEpw] = useState(geometry.elements_per_wavelength ?? 10);
  const busy = isProcessing(geometry) || remesh.isPending;
  const valid = mode === 'edge' ? edge > 0 : freq > 0 && epw > 0;
  const submit = () => {
    const req: RemeshRequest = mode === 'edge' ? { edge_length_m: edge } : { frequency_hz: freq, elements_per_wavelength: epw };
    remesh.mutate(
      { id: geometry.id, req },
      {
        onSuccess: (g) => {
          if (mode === 'freq' && !g.mesh_frequency_hz) setGeometryFreq(g.id, freq);
          pushToast('success', i18n.geometry.remesh.started);
          onStarted?.();
        },
      },
    );
  };
  return (
    <form
      className="fieldset"
      aria-label={i18n.geometry.remesh.title}
      data-testid="remesh-form"
      onSubmit={(e) => {
        e.preventDefault();
        if (valid && !busy) submit();
      }}
    >
      <div className="faint small">{i18n.geometry.remesh.hint}</div>
      <Field group label={i18n.geometry.meshSize}>
        <Toggle
          value={mode}
          onChange={setMode}
          options={[
            { value: 'edge', label: i18n.geometry.byEdge },
            { value: 'freq', label: i18n.geometry.byFreq },
          ]}
        />
      </Field>
      {mode === 'edge' ? (
        <Field label={`${i18n.geometry.edgeLength} (m)`}>
          <NumInput aria-label={i18n.geometry.edgeLength} value={edge} onChange={setEdge} />
        </Field>
      ) : (
        <div className="grid-2">
          <Field label={i18n.geometry.frequency}>
            <FreqInput valueHz={freq} onChange={setFreq} />
          </Field>
          <Field label={i18n.geometry.epw}>
            <NumInput aria-label={i18n.geometry.epw} value={epw} onChange={setEpw} step={1} />
          </Field>
        </div>
      )}
      {remesh.error && (
        <div className="alert err" role="alert">
          <span>⚠</span>
          <span>{bt(remesh.error.message)}</span>
        </div>
      )}
      <button className="btn primary block" type="submit" disabled={!valid || busy}>
        {remesh.isPending ? i18n.geometry.remesh.submitting : isProcessing(geometry) ? i18n.geometry.remesh.busy : i18n.geometry.remesh.submit}
      </button>
    </form>
  );
}
