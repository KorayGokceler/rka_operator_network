import { bt, useT } from '../i18n';
import type { ModelAccuracy, ModelDomain } from '../api/demo';
import { Section } from './Shell';
import { formatFrequency, formatNumber } from '../lib/format';

/**
 * What stands next to every number of the surrogate: that it is a prediction, the measured test error of its model
 * card (or that there is none), and whether the request is outside what the model was trained on.
 */
export function ModelNote({ accuracy, domain, titled }: { accuracy?: ModelAccuracy | null; domain?: ModelDomain | null; titled?: boolean }) {
  const i18n = useT();
  const T = i18n.model;
  const labels: Record<string, string> = { ...i18n.demo.paramLabels, ...i18n.demo.uav.labels };
  const reason = (r: ModelDomain['reasons'][number]) =>
    r.code === 'frequency'
      ? T.reasonFrequency(formatFrequency(r.value), formatFrequency(r.lo), formatFrequency(r.hi))
      : r.code === 'parameter'
        ? T.reasonParameter(labels[r.name] ?? bt(r.name), formatNumber(r.value, 4), formatNumber(r.lo, 4), formatNumber(r.hi, 4))
        : T.reasonFar;
  return (
    <span className="model-note" data-testid="model-note">
      <span title={accuracy ? T.measuredHint : T.notMeasuredHint}>
        {!titled && `${T.prediction} · `}
        {accuracy ? T.measured(formatNumber(accuracy.rms_db, 2)) : T.notMeasured}
      </span>
      {domain && domain.status !== 'inside' && (
        <span className={domain.status === 'outside' ? 'alert err' : 'alert'} data-testid="model-domain" data-status={domain.status}>
          {domain.status === 'outside' ? T.outside : T.edge} {domain.reasons.map(reason).join('; ')}
        </span>
      )}
    </span>
  );
}

/** The limits of the physics behind every number (solver and model alike), as a drawer section. */
export function Assumptions() {
  const T = useT().assumptions;
  return (
    <Section id="assumptions" title={T.title} value={T.short} testId="assumptions">
      <ul className="small plain-list">
        {T.items.map((s) => (
          <li key={s}>{s}</li>
        ))}
      </ul>
    </Section>
  );
}
