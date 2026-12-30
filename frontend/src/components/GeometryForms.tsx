import { useEffect, useMemo, useState } from 'react';
import { bt, useT } from '../i18n';
import { useGenerateGeometry, useShapes, useUploadGeometry } from '../api/hooks';
import type { Geometry, MeshSpec } from '../api/types';
import { usePrefs } from '../store/ui';
import { isCadFile, UPLOAD_ACCEPT } from '../lib/cad';
import { formatBytes } from '../lib/format';
import { Field, FreqInput, Loading, NumInput, ProgressBar, Toggle } from './ui';

export function CreateGeometryForm({ onCreated }: { onCreated: (g: Geometry) => void }) {
  const i18n = useT();
  const shapes = useShapes();
  const gen = useGenerateGeometry();
  const setGeometryFreq = usePrefs((s) => s.setGeometryFreq);
  const [shape, setShape] = useState<string>('');
  const [params, setParams] = useState<Record<string, number>>({});
  const [meshMode, setMeshMode] = useState<'edge' | 'freq'>('edge');
  const [edge, setEdge] = useState(0.1);
  const [freq, setFreq] = useState(3e8);
  const [epw, setEpw] = useState(10);
  const [name, setName] = useState('');

  const def = useMemo(() => shapes.data?.find((s) => s.shape === shape), [shapes.data, shape]);

  useEffect(() => {
    if (shapes.data && !shape && shapes.data.length) setShape(shapes.data[0].shape);
  }, [shapes.data, shape]);

  useEffect(() => {
    if (def) setParams(Object.fromEntries(def.params.map((p) => [p.name, p.default])));
  }, [def]);

  if (shapes.isLoading) return <Loading />;
  if (!def) return null;

  const valid =
    def.params.every((p) => params[p.name] > (p.min ?? 0) - 1e-12 && params[p.name] > 0) &&
    (meshMode === 'edge' ? edge > 0 : freq > 0 && epw > 0);

  const submit = () => {
    const mesh: MeshSpec = meshMode === 'edge' ? { edge_length_m: edge } : { frequency_hz: freq, elements_per_wavelength: epw };
    gen.mutate(
      { shape: def.shape, params, mesh, name: name.trim() || undefined },
      {
        onSuccess: (g) => {
          // fallback for backends that do not report mesh_frequency_hz: remember the generation frequency client-side
          if (meshMode === 'freq' && !g.mesh_frequency_hz) setGeometryFreq(g.id, freq);
          onCreated(g);
        },
      },
    );
  };

  return (
    <form
      className="fieldset"
      onSubmit={(e) => {
        e.preventDefault();
        if (valid) submit();
      }}
    >
      <Field label={i18n.geometry.shape}>
        <select value={shape} onChange={(e) => setShape(e.target.value)} aria-label={i18n.geometry.shape}>
          {shapes.data!.map((s) => (
            <option key={s.shape} value={s.shape}>
              {bt(s.label)}
            </option>
          ))}
        </select>
      </Field>
      <div className="grid-2">
        {def.params.map((p) => (
          <Field key={p.name} label={`${bt(p.label)}${p.unit ? ` (${p.unit})` : ''}`}>
            <NumInput
              aria-label={bt(p.label)}
              value={params[p.name] ?? p.default}
              min={p.min}
              max={p.max}
              step={0.1}
              onChange={(v) => setParams((s) => ({ ...s, [p.name]: v }))}
            />
          </Field>
        ))}
      </div>
      <Field group label={i18n.geometry.meshSize}>
        <Toggle
          value={meshMode}
          onChange={setMeshMode}
          options={[
            { value: 'edge', label: i18n.geometry.byEdge },
            { value: 'freq', label: i18n.geometry.byFreq },
          ]}
        />
      </Field>
      {meshMode === 'edge' ? (
        <Field label={`${i18n.geometry.edgeLength} (m)`}>
          <NumInput aria-label={i18n.geometry.edgeLength} value={edge} onChange={setEdge} step={0.01} />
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
      <Field label={i18n.geometry.name}>
        <input type="text" value={name} onChange={(e) => setName(e.target.value)} />
      </Field>
      <button className="btn primary block" type="submit" disabled={!valid || gen.isPending}>
        {gen.isPending ? i18n.geometry.generating : i18n.geometry.generate}
      </button>
    </form>
  );
}

export function UploadGeometryForm({ onCreated }: { onCreated: (g: Geometry) => void }) {
  const i18n = useT();
  const up = useUploadGeometry();
  const [file, setFile] = useState<File | null>(null);
  const isCad = isCadFile(file?.name);
  const [edge, setEdge] = useState(0.01);
  const [scale, setScale] = useState(1);
  const [name, setName] = useState('');
  // bytes sent so far: shown only while the file travels to the server; processing continues in the background
  const [sent, setSent] = useState<{ loaded: number; total: number } | null>(null);
  return (
    <form
      className="fieldset"
      onSubmit={(e) => {
        e.preventDefault();
        if (!file) return;
        setSent({ loaded: 0, total: file.size });
        up.mutate(
          {
            file,
            scale,
            edgeLength: isCad ? edge : undefined,
            name: name.trim() || undefined,
            onProgress: (loaded, total) => setSent({ loaded, total }),
          },
          { onSuccess: (g) => onCreated(g), onSettled: () => setSent(null) },
        );
      }}
    >
      <Field label={i18n.geometry.file}>
        <input
          type="file"
          accept={UPLOAD_ACCEPT}
          aria-label={i18n.geometry.file}
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          style={{ fontSize: 12, color: 'var(--text-dim)' }}
        />
      </Field>
      <div className="grid-2">
        {isCad && (
          <Field label={i18n.geometry.cadEdge}>
            <NumInput aria-label={i18n.geometry.cadEdge} value={edge} onChange={setEdge} />
          </Field>
        )}
        <Field label={isCad ? i18n.geometry.cadScale : i18n.geometry.scale}>
          <NumInput aria-label={isCad ? i18n.geometry.cadScale : i18n.geometry.scale} value={scale} onChange={setScale} />
        </Field>
        <Field label={i18n.geometry.name}>
          <input type="text" value={name} onChange={(e) => setName(e.target.value)} />
        </Field>
      </div>
      {isCad && <div className="faint small">{i18n.geometry.cadHint}</div>}
      {up.isPending && sent && (
        <div className="stack" style={{ gap: 4 }} data-testid="upload-progress">
          <ProgressBar label={i18n.a11y.upload} fraction={sent.total > 0 ? sent.loaded / sent.total : 0} />
          <div className="faint small">
            {i18n.geometry.uploadingPct}: {formatBytes(sent.loaded)} / {formatBytes(sent.total)} (
            {Math.round((sent.total > 0 ? sent.loaded / sent.total : 0) * 100)}%)
          </div>
        </div>
      )}
      <button className="btn primary block" type="submit" disabled={!file || !(scale > 0) || (isCad && !(edge > 0)) || up.isPending}>
        {up.isPending ? i18n.geometry.uploading : i18n.common.upload}
      </button>
    </form>
  );
}
