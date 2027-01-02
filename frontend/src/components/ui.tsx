import { useEffect, useRef, useState, type ReactNode } from 'react';
import { useT } from '../i18n';
import type { JobStatus } from '../api/types';
import { FREQ_UNIT_FACTOR, bestFreqUnit, fromHz, toHz, type FreqUnit } from '../lib/format';

export function Panel(props: {
  title?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
  bodyClass?: string;
  noBody?: boolean;
}) {
  return (
    <section className={`panel ${props.className ?? ''}`}>
      {(props.title || props.actions) && (
        <div className="panel-head">
          <h2>{props.title}</h2>
          <span className="spacer" />
          {props.actions}
        </div>
      )}
      {props.noBody ? props.children : <div className={`panel-body ${props.bodyClass ?? ''}`}>{props.children}</div>}
    </section>
  );
}

export function Spinner() {
  const i18n = useT();
  return <span className="spinner" role="status" aria-label={i18n.common.loading} />;
}

export function Loading({ text }: { text?: string }) {
  const i18n = useT();
  return (
    <div className="loading-box">
      <Spinner />
      <span>{text ?? i18n.common.loading}</span>
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="empty">{children}</div>;
}

/** `unreliable`: completed, but some excitations did not converge. */
export function StatusBadge({ status, unreliable }: { status: JobStatus; unreliable?: boolean }) {
  const i18n = useT();
  if (unreliable) return <span className="badge err">{i18n.results.warnings.status}</span>;
  return (
    <span className={`badge ${status}`}>
      {status === 'running' && <span className="dot" />}
      {i18n.status[status]}
    </span>
  );
}

export function KV({ items }: { items: [ReactNode, ReactNode][] }) {
  return (
    <dl className="kv">
      {items.map(([k, v], i) => (
        <div key={i} style={{ display: 'contents' }}>
          <dt>{k}</dt>
          <dd>{v}</dd>
        </div>
      ))}
    </dl>
  );
}

/** Labelled form row. Use `group` for composite controls (toggles, chip rows) so the label does not wrap buttons. */
export function Field(props: { label: ReactNode; children: ReactNode; hint?: ReactNode; group?: boolean }) {
  const inner = (
    <>
      <span className="lbl">{props.label}</span>
      {props.children}
      {props.hint && <span className="faint small">{props.hint}</span>}
    </>
  );
  return props.group ? (
    <div className="field" role="group">
      {inner}
    </div>
  ) : (
    <label className="field">{inner}</label>
  );
}

/** Numeric input that keeps the raw text while typing and commits valid numbers. */
export function NumInput(props: {
  value: number;
  onChange: (v: number) => void;
  min?: number;
  max?: number;
  step?: number;
  invalid?: boolean;
  'aria-label'?: string;
  disabled?: boolean;
}) {
  const [text, setText] = useState(String(props.value));
  const [focused, setFocused] = useState(false);
  useEffect(() => {
    if (!focused) setText(String(props.value));
  }, [props.value, focused]);
  const parsed = Number(text.replace(',', '.'));
  const bad = text.trim() === '' || !Number.isFinite(parsed) || props.invalid;
  return (
    <input
      type="text"
      inputMode="decimal"
      className={bad ? 'invalid' : undefined}
      value={text}
      aria-label={props['aria-label']}
      disabled={props.disabled}
      onFocus={() => setFocused(true)}
      onBlur={() => {
        setFocused(false);
        setText(String(props.value));
      }}
      onChange={(e) => {
        setText(e.target.value);
        const v = Number(e.target.value.replace(',', '.'));
        if (e.target.value.trim() !== '' && Number.isFinite(v)) props.onChange(v);
      }}
      onKeyDown={(e) => {
        if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
          e.preventDefault();
          const st = props.step ?? 1;
          const nv = props.value + (e.key === 'ArrowUp' ? st : -st);
          const clamped = Math.min(props.max ?? Infinity, Math.max(props.min ?? -Infinity, nv));
          const rounded = Number(clamped.toPrecision(12));
          props.onChange(rounded);
          setText(String(rounded));
        }
      }}
    />
  );
}

/**
 * Frequency input with Hz/kHz/MHz/GHz unit selector. Value is always Hz.
 * Changing the unit re-interprets the typed number ("1" + MHz -> GHz = 1 GHz); it does not convert it.
 */
export function FreqInput(props: { valueHz: number; onChange: (hz: number) => void; label?: string }) {
  const i18n = useT();
  const [unit, setUnit] = useState<FreqUnit>(() => bestFreqUnit(props.valueHz));
  const emitted = useRef<number | null>(null);
  // an externally changed value (other geometry, reset) picks the best unit again; own edits keep the unit
  useEffect(() => {
    if (emitted.current !== props.valueHz && props.valueHz > 0) setUnit(bestFreqUnit(props.valueHz));
    emitted.current = null;
  }, [props.valueHz]);
  const emit = (hz: number) => {
    emitted.current = hz;
    props.onChange(hz);
  };
  const shown = Number(fromHz(props.valueHz, unit).toPrecision(10));
  return (
    <div className="input-unit">
      <NumInput
        aria-label={props.label ?? i18n.setup.frequency}
        value={shown}
        onChange={(v) => emit(toHz(v, unit))}
        min={0}
      />
      <select
        aria-label={i18n.common.unit}
        value={unit}
        onChange={(e) => {
          const next = e.target.value as FreqUnit;
          setUnit(next);
          emit(toHz(shown, next));
        }}
      >
        {(Object.keys(FREQ_UNIT_FACTOR) as FreqUnit[]).map((u) => (
          <option key={u} value={u}>
            {u}
          </option>
        ))}
      </select>
    </div>
  );
}

export function Toggle<T extends string>(props: {
  value: T;
  onChange: (v: T) => void;
  options: { value: T; label: ReactNode; disabled?: boolean }[];
}) {
  return (
    <div className="toggle" role="group">
      {props.options.map((o) => (
        <button
          key={o.value}
          type="button"
          className={props.value === o.value ? 'on' : ''}
          disabled={o.disabled}
          onClick={() => props.onChange(o.value)}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Tabs<T extends string>(props: {
  value: T;
  onChange: (v: T) => void;
  tabs: { value: T; label: ReactNode }[];
}) {
  return (
    <div className="tabs" role="tablist">
      {props.tabs.map((t) => (
        <button
          key={t.value}
          role="tab"
          aria-selected={props.value === t.value}
          className={props.value === t.value ? 'on' : ''}
          onClick={() => props.onChange(t.value)}
        >
          {t.label}
        </button>
      ))}
    </div>
  );
}

export function Check(props: {
  checked: boolean;
  onChange: (v: boolean) => void;
  children: ReactNode;
  disabled?: boolean;
}) {
  return (
    <label className={`check ${props.disabled ? 'disabled' : ''}`}>
      <input type="checkbox" checked={props.checked} disabled={props.disabled} onChange={(e) => props.onChange(e.target.checked)} />
      {props.children}
    </label>
  );
}

/** ``label``: what is progressing (the accessible name of the bar). */
export function ProgressBar({ fraction, large, ok, label }: { fraction: number; label: string; large?: boolean; ok?: boolean }) {
  const pct = Math.max(0, Math.min(1, fraction)) * 100;
  return (
    <div
      className={`progress ${large ? 'lg' : ''} ${ok ? 'ok' : ''}`}
      role="progressbar"
      aria-label={label}
      aria-valuenow={Math.round(pct)}
      aria-valuemin={0}
      aria-valuemax={100}
    >
      <div style={{ width: `${pct}%` }} />
    </div>
  );
}

/** File chooser with translated words (the native control speaks the browser's language). */
export function FileInput({ label, accept, file, onFile }: { label: string; accept?: string; file: File | null; onFile: (f: File | null) => void }) {
  const T = useT().common;
  const input = useRef<HTMLInputElement>(null);
  return (
    <span className="file-input">
      <input ref={input} className="visually-hidden" type="file" accept={accept} aria-label={label} aria-hidden="true" tabIndex={-1} onChange={(e) => onFile(e.target.files?.[0] ?? null)} />
      <button type="button" className="btn sm" onClick={() => input.current?.click()}>
        {T.chooseFile}
      </button>
      <span className="small muted" data-testid="file-name">
        {file?.name ?? T.noFile}
      </span>
    </span>
  );
}
