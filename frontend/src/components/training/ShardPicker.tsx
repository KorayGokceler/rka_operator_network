import { useMemo, useState } from 'react';
import { getT, useT } from '../../i18n';
import type { TrainingFile } from '../../api/training';
import { formatBytes, formatInt } from '../../lib/format';


/** One line of a `datagen subset` selection: frequencies, current / field label specs, splits. */
function subsetText(spec: Record<string, unknown>): string {
  const t = getT().training.subset;
  const parts: string[] = [];
  const fr = spec.freq_indices;
  if (Array.isArray(fr)) parts.push(t.freqs(fr.join(',')));
  if (spec.coef) parts.push(t.coef(String(spec.coef)));
  if (spec.eval_coef && spec.eval_coef !== spec.coef) parts.push(t.evalCoef(String(spec.eval_coef)));
  if (spec.field) parts.push(t.field(String(spec.field)));
  if (Array.isArray(spec.splits)) parts.push(t.splits(spec.splits.join(',')));
  return parts.join(' · ');
}

function splitsText(s: Record<string, number>): string {
  return Object.entries(s)
    .map(([k, v]) => `${k} ${formatInt(v)}`)
    .join(' · ');
}

/** Shard files of the dataset folders grouped by folder, with "whole folder" selection. */
export function ShardPicker(props: {
  files: TrainingFile[];
  selected: string[];
  onChange: (paths: string[]) => void;
  scanning: boolean;
}) {
  const t = useT().training;
  const [query, setQuery] = useState('');
  const sel = useMemo(() => new Set(props.selected), [props.selected]);
  const groups = useMemo(() => {
    const q = query.trim().toLowerCase();
    const m = new Map<string, TrainingFile[]>();
    for (const f of props.files) {
      if (q && !f.name.toLowerCase().includes(q) && !f.root.toLowerCase().includes(q)) continue;
      const g = `${f.root}${f.folder ? `/${f.folder}` : ''}`;
      const list = m.get(g) ?? [];
      list.push(f);
      m.set(g, list);
    }
    return [...m.entries()].sort((a, b) => a[0].localeCompare(b[0]));
  }, [props.files, query]);

  const toggle = (paths: string[], on: boolean) => {
    const next = new Set(sel);
    for (const p of paths) {
      if (on) next.add(p);
      else next.delete(p);
    }
    props.onChange(props.files.filter((f) => next.has(f.path)).map((f) => f.path));
  };

  const chosen = props.files.filter((f) => sel.has(f.path));
  const nDesigns = chosen.reduce((a, f) => a + (f.n_designs || 0), 0);

  if (!props.files.length) {
    return <div className="small faint">{props.scanning ? t.scanning : t.noShards}</div>;
  }
  return (
    <div className="stack" style={{ gap: 8 }} data-testid="shard-picker">
      <div className="row wrap">
        <input
          type="text"
          value={query}
          placeholder={t.shardFilter}
          onChange={(e) => setQuery(e.target.value)}
          style={{ flex: '1 1 200px', maxWidth: 320 }}
          aria-label={t.shardFilter}
        />
        <span className="small muted">{t.selection(chosen.length, nDesigns)}</span>
        <span className="spacer" />
        {chosen.length > 0 && (
          <button type="button" className="btn sm ghost" onClick={() => props.onChange([])}>
            {t.clearSel}
          </button>
        )}
        {props.scanning && <span className="small faint">{t.scanning}</span>}
      </div>
      <div className="tr-shards">
        {groups.map(([folder, files]) => {
          const all = files.every((f) => sel.has(f.path));
          const some = files.some((f) => sel.has(f.path));
          return (
            <div key={folder} className="tr-shard-group">
              <div className="tr-shard-folder">
                <span className="mono small tr-ellipsis" title={folder}>
                  {folder}
                </span>
                <span className="spacer" />
                {files.length > 1 && (
                  <label className="check small">
                    <input
                      type="checkbox"
                      checked={all}
                      ref={(el) => {
                        if (el) el.indeterminate = some && !all;
                      }}
                      onChange={(e) => toggle(files.map((f) => f.path), e.target.checked)}
                    />
                    {t.wholeFolder} ({files.length})
                  </label>
                )}
              </div>
              {files.map((f) => (
                <label key={f.path} className={`tr-shard ${sel.has(f.path) ? 'on' : ''}`} title={f.path}>
                  <input
                    type="checkbox"
                    checked={sel.has(f.path)}
                    onChange={(e) => toggle([f.path], e.target.checked)}
                  />
                  <span className="mono tr-ellipsis">{f.name.split('/').pop()}</span>
                  <span className="spacer" />
                  <span className="small faint tr-shard-meta">
                    {t.nDesigns(formatInt(f.n_designs))}
                    {Object.keys(f.splits).length > 0 && ` · ${splitsText(f.splits)}`}
                    {f.frequencies_hz.length > 0 && ` · ${t.nFreqs(f.frequencies_hz.length)}`}
                    {` · ${formatBytes(f.size_bytes)}`}
                  </span>
                  {f.pack && (
                    <span
                      className="badge done"
                      title={f.pack.subset ? t.subsetTitle(subsetText(f.pack.subset)) : t.packTitle(f.pack.sources)}
                    >
                      {f.pack.subset ? t.subsetBadge : t.packBadge}
                    </span>
                  )}
                  {f.on_drive && <span className="badge cancelled">{t.onDrive}</span>}
                </label>
              ))}
            </div>
          );
        })}
      </div>
    </div>
  );
}
