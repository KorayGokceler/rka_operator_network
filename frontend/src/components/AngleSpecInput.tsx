import { tr } from '../i18n/tr';
import { type AngleForm, type AngleMode, angleFormToSpec } from '../lib/jobForm';
import { countAngleSpec } from '../lib/angles';
import { NumInput, Toggle } from './ui';

export function AngleSpecInput(props: { label: string; value: AngleForm; onChange: (v: AngleForm) => void }) {
  const { value: v, onChange } = props;
  const set = (patch: Partial<AngleForm>) => onChange({ ...v, ...patch });
  const spec = angleFormToSpec(v);
  const count = spec === null ? 0 : countAngleSpec(spec);
  const bad = spec === null || count === 0;
  return (
    <div className="stack" style={{ gap: 6 }} role="group" aria-label={props.label}>
      <div className="row">
        <span className="lbl muted small" style={{ fontWeight: 500, flex: 1 }}>
          {props.label}
        </span>
        <Toggle<AngleMode>
          value={v.mode}
          onChange={(mode) => set({ mode })}
          options={[
            { value: 'single', label: tr.setup.angleSingle },
            { value: 'range', label: tr.setup.angleRange },
            { value: 'list', label: tr.setup.angleList },
          ]}
        />
      </div>
      {v.mode === 'single' && (
        <NumInput aria-label={props.label} value={v.single} onChange={(single) => set({ single })} step={1} />
      )}
      {v.mode === 'range' && (
        <div className="grid-3">
          <label className="field">
            <span className="lbl">{tr.setup.start}</span>
            <NumInput aria-label={`${props.label} ${tr.setup.start}`} value={v.start} onChange={(start) => set({ start })} />
          </label>
          <label className="field">
            <span className="lbl">{tr.setup.stop}</span>
            <NumInput aria-label={`${props.label} ${tr.setup.stop}`} value={v.stop} onChange={(stop) => set({ stop })} />
          </label>
          <label className="field">
            <span className="lbl">{tr.setup.step}</span>
            <NumInput aria-label={`${props.label} ${tr.setup.step}`} value={v.step} onChange={(step) => set({ step })} />
          </label>
        </div>
      )}
      {v.mode === 'list' && (
        <input
          type="text"
          aria-label={props.label}
          className={bad ? 'invalid' : undefined}
          placeholder={tr.setup.listHint}
          value={v.list}
          onChange={(e) => set({ list: e.target.value })}
        />
      )}
      <div className={`small ${bad ? '' : 'faint'}`} style={bad ? { color: 'var(--err)' } : undefined}>
        {bad ? tr.setup.errors.angle : `${count} ${tr.setup.count}`}
      </div>
    </div>
  );
}
