import { memo, useEffect, useMemo, useState } from 'react';
import { bt, useT } from '../../i18n';
import type { Flat, SchemaEntry } from '../../api/training';
import { formatValue, parseInput, sameValue } from '../../lib/training';


export type ValueOrigin = 'preset' | 'auto' | 'manual';

/** One editable config key. Keeps the typed text locally and commits parsed values. */
const ConfigRow = memo(function ConfigRow(props: {
  entry: SchemaEntry;
  value: unknown;
  presetValue: unknown;
  origin: ValueOrigin;
  reason?: string;
  onChange: (key: string, value: unknown) => void;
  onReset: (key: string) => void;
}) {
  const t = useT().training;
  const { entry, value, presetValue, origin } = props;
  const changed = !sameValue(value, presetValue);
  const [text, setText] = useState(formatValue(value));
  const [error, setError] = useState<string | null>(null);
  const [focused, setFocused] = useState(false);
  useEffect(() => {
    if (!focused) {
      setText(formatValue(value));
      setError(null);
    }
  }, [value, focused]);

  const commit = (raw: string) => {
    const r = parseInput(entry, raw);
    setError(r.error);
    if (!r.error && !sameValue(r.value, value)) props.onChange(entry.key, r.value);
  };

  let input;
  if (entry.read_only) {
    input = (
      <span className="mono small faint tr-cfg-ro" title={formatValue(value)}>
        {formatValue(value)} · {t.readOnly}
      </span>
    );
  } else if (entry.type === 'bool' && !entry.nullable) {
    input = (
      <input
        type="checkbox"
        aria-label={entry.key}
        checked={!!value}
        onChange={(e) => props.onChange(entry.key, e.target.checked)}
      />
    );
  } else if (entry.choices && entry.choices.length) {
    const opts = entry.choices.map((c) => formatValue(c));
    const cur = formatValue(value);
    input = (
      <select
        aria-label={entry.key}
        value={cur}
        onChange={(e) => {
          const i = opts.indexOf(e.target.value);
          props.onChange(entry.key, i >= 0 ? entry.choices![i] : e.target.value);
        }}
      >
        {!opts.includes(cur) && <option value={cur}>{cur}</option>}
        {opts.map((o) => (
          <option key={o} value={o}>
            {o}
          </option>
        ))}
      </select>
    );
  } else {
    input = (
      <input
        type="text"
        aria-label={entry.key}
        className={error ? 'invalid' : undefined}
        value={text}
        spellCheck={false}
        onFocus={() => setFocused(true)}
        onChange={(e) => {
          setText(e.target.value);
          const r = parseInput(entry, e.target.value);
          setError(r.error);
          // numbers / booleans commit while typing; free text on blur
          if (!r.error && (entry.type === 'int' || entry.type === 'float')) props.onChange(entry.key, r.value);
        }}
        onBlur={(e) => {
          setFocused(false);
          commit(e.target.value);
        }}
        onKeyDown={(e) => {
          if (e.key === 'Enter') commit((e.target as HTMLInputElement).value);
          if (e.key === 'Escape') {
            setText(formatValue(value));
            setError(null);
          }
        }}
      />
    );
  }

  return (
    <div className={`tr-cfg-row ${changed ? 'changed' : ''} ${origin}`} data-key={entry.key}>
      <div className="tr-cfg-key">
        <span className="mono">{entry.key.split('.').slice(1).join('.') || entry.key}</span>
        {origin === 'auto' && (
          <span className="badge running" title={bt(props.reason) ?? undefined}>
            {t.auto}
          </span>
        )}
        {origin === 'manual' && changed && <span className="badge warn">{t.changed}</span>}
        {origin === 'preset' && changed && <span className="badge cancelled">{t.changed}</span>}
      </div>
      <div className="tr-cfg-input">
        {input}
        {!entry.read_only && origin !== 'preset' && (
          <button
            type="button"
            className="btn sm ghost"
            title={`${t.reset}: ${formatValue(presetValue)}`}
            onClick={() => props.onReset(entry.key)}
          >
            ↺
          </button>
        )}
      </div>
      <div className="tr-cfg-help small faint">
        {error ? <span style={{ color: 'var(--err)' }}>{parseInput(entry, text).error ?? error}</span> : bt(entry.help)}
        {origin === 'auto' && props.reason && <span className="tr-cfg-reason"> · {bt(props.reason)}</span>}
        {changed && (
          <span className="tr-cfg-preset">
            {' '}
            · {t.presetValue}: <span className="mono">{formatValue(presetValue)}</span>
          </span>
        )}
      </div>
    </div>
  );
});

/**
 * Every key of the resolved training config, grouped by section, with search, "only changed" filter, highlights
 * against the preset and per-key reset. Auto-tuned keys are marked and become manual once edited.
 */
export function ConfigEditor(props: {
  schema: SchemaEntry[];
  sectionTitles: Record<string, string>;
  values: Flat;
  preset: Flat;
  origins: Record<string, ValueOrigin>;
  reasons: Record<string, string>;
  onChange: (key: string, value: unknown) => void;
  onReset: (key: string) => void;
  onResetAll: () => void;
}) {
  const t = useT().training;
  const [query, setQuery] = useState('');
  const [onlyChanged, setOnlyChanged] = useState(false);
  const [open, setOpen] = useState<Record<string, boolean>>({});

  const nChanged = useMemo(
    () => props.schema.filter((e) => !sameValue(props.values[e.key], props.preset[e.key])).length,
    [props.schema, props.values, props.preset],
  );

  const groups = useMemo(() => {
    const q = query.trim().toLowerCase();
    const out = new Map<string, SchemaEntry[]>();
    for (const e of props.schema) {
      if (q && !e.key.toLowerCase().includes(q) && !bt(e.help).toLowerCase().includes(q)) continue;
      if (onlyChanged && sameValue(props.values[e.key], props.preset[e.key])) continue;
      const list = out.get(e.section) ?? [];
      list.push(e);
      out.set(e.section, list);
    }
    return [...out.entries()];
    // eslint-disable-next-line react-hooks/exhaustive-deps -- bt() depends on the language, like t
  }, [props.schema, props.values, props.preset, query, onlyChanged, t]);

  const filtering = !!query.trim() || onlyChanged;

  return (
    <div className="stack" style={{ gap: 10 }} data-testid="config-editor">
      <div className="row wrap">
        <input
          type="text"
          placeholder={t.search}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          style={{ flex: '1 1 220px', maxWidth: 360 }}
          aria-label={t.search}
        />
        <label className="check">
          <input type="checkbox" checked={onlyChanged} onChange={(e) => setOnlyChanged(e.target.checked)} />
          {t.onlyChanged}
        </label>
        <span className="spacer" />
        <span className="small muted">{t.nChanged(nChanged)}</span>
        <button type="button" className="btn sm" disabled={nChanged === 0} onClick={props.onResetAll}>
          {t.reset}
        </button>
      </div>
      {groups.length === 0 && <div className="small faint">—</div>}
      {groups.map(([section, entries]) => {
        const isOpen = filtering || (open[section] ?? false); // advanced area: folded until asked for
        const changedHere = entries.filter((e) => !sameValue(props.values[e.key], props.preset[e.key])).length;
        return (
          <div key={section} className="tr-cfg-section">
            <button
              type="button"
              className="tr-cfg-section-head"
              aria-expanded={isOpen}
              onClick={() => setOpen((o) => ({ ...o, [section]: !isOpen }))}
            >
              <span>{isOpen ? '▾' : '▸'}</span>
              <span className="section-title" style={{ margin: 0, border: 0, padding: 0 }}>
                {bt(props.sectionTitles[section]) ?? section}
              </span>
              <span className="small faint">
                {entries.length}
                {changedHere > 0 && ` · ${t.nChanged(changedHere)}`}
              </span>
            </button>
            {isOpen && (
              <div className="tr-cfg-rows">
                {entries.map((e) => (
                  <ConfigRow
                    key={e.key}
                    entry={e}
                    value={props.values[e.key]}
                    presetValue={props.preset[e.key]}
                    origin={props.origins[e.key] ?? 'preset'}
                    reason={props.reasons[e.key]}
                    onChange={props.onChange}
                    onReset={props.onReset}
                  />
                ))}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

/** Read-only diff table of a run's config against its preset. */
export function ConfigDiffTable(props: { diff: { key: string; value: unknown; baseline: unknown }[] }) {
  const t = useT().training;
  if (!props.diff.length) return <div className="small faint">{t.noDiff}</div>;
  return (
    <table className="table tr-table-compact">
      <thead>
        <tr>
          <th>{t.key}</th>
          <th>{t.runValue}</th>
          <th>{t.presetValue}</th>
        </tr>
      </thead>
      <tbody>
        {props.diff.map((d) => (
          <tr key={d.key}>
            <td className="mono">{d.key}</td>
            <td className="mono">{formatValue(d.value)}</td>
            <td className="mono faint">{formatValue(d.baseline)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
