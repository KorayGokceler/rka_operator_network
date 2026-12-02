import { useState } from 'react';
import { tr } from '../i18n/tr';
import { useRemeshGeometry } from '../api/hooks';
import type { Geometry, RemeshRequest } from '../api/types';
import { isFailed, isProcessing, progressFraction, stageText } from '../lib/geometry';
import { usePrefs, useUi } from '../store/ui';
import { Field, FreqInput, NumInput, ProgressBar, Toggle } from './ui';

/** "İşleniyor…" / "Başarısız" badge; renders nothing for ready geometries. */
export function GeometryStatusBadge({ geometry }: { geometry: Geometry }) {
  if (isProcessing(geometry)) {
    return (
      <span className="badge running" data-testid="geometry-processing-badge">
        <span className="dot" />
        {tr.geometry.processing}
      </span>
    );
  }
  if (isFailed(geometry)) {
    return (
      <span className="badge failed" data-testid="geometry-failed-badge">
        {tr.geometry.failed}
      </span>
    );
  }
  return null;
}

/** Stage text + progress bar of a geometry being processed (compact form for list rows). */
export function GeometryProgressInfo({ geometry, compact }: { geometry: Geometry; compact?: boolean }) {
  const p = geometry.progress;
  const text = p?.message && !compact ? `${stageText(p)} — ${p.message}` : stageText(p);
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
  if (isFailed(geometry)) {
    return (
      <div className="alert err" role="alert" data-testid="geometry-error">
        <span>⚠</span>
        <span>
          {tr.geometry.failedHint}: {geometry.error ?? tr.common.unknown}
        </span>
      </div>
    );
  }
  return (
    <div className="stack" style={{ gap: 10 }}>
      <GeometryProgressInfo geometry={geometry} />
      <div className="faint small">{tr.geometry.processingHint}</div>
    </div>
  );
}

/** Re-mesh a CAD / generated geometry at a new size without re-uploading it. */
export function RemeshForm({ geometry, onStarted }: { geometry: Geometry; onStarted?: () => void }) {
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
          pushToast('success', tr.geometry.remesh.started);
          onStarted?.();
        },
      },
    );
  };
  return (
    <form
      className="fieldset"
      aria-label={tr.geometry.remesh.title}
      data-testid="remesh-form"
      onSubmit={(e) => {
        e.preventDefault();
        if (valid && !busy) submit();
      }}
    >
      <div className="faint small">{tr.geometry.remesh.hint}</div>
      <Field group label={tr.geometry.meshSize}>
        <Toggle
          value={mode}
          onChange={setMode}
          options={[
            { value: 'edge', label: tr.geometry.byEdge },
            { value: 'freq', label: tr.geometry.byFreq },
          ]}
        />
      </Field>
      {mode === 'edge' ? (
        <Field label={`${tr.geometry.edgeLength} (m)`}>
          <NumInput aria-label={tr.geometry.edgeLength} value={edge} onChange={setEdge} />
        </Field>
      ) : (
        <div className="grid-2">
          <Field label={tr.geometry.frequency}>
            <FreqInput valueHz={freq} onChange={setFreq} />
          </Field>
          <Field label={tr.geometry.epw}>
            <NumInput aria-label={tr.geometry.epw} value={epw} onChange={setEpw} step={1} />
          </Field>
        </div>
      )}
      {remesh.error && (
        <div className="alert err" role="alert">
          <span>⚠</span>
          <span>{remesh.error.message}</span>
        </div>
      )}
      <button className="btn primary block" type="submit" disabled={!valid || busy}>
        {remesh.isPending ? tr.geometry.remesh.submitting : isProcessing(geometry) ? tr.geometry.remesh.busy : tr.geometry.remesh.submit}
      </button>
    </form>
  );
}
