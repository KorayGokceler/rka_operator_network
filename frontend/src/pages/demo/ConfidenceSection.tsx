import { useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { bt, useT } from '../../i18n';
import { calibrateDemo, type DemoConfidence, type DemoConfidenceStatus } from '../../api/demo';
import { confidenceAt } from '../../lib/demo';
import { Field, Spinner, Toggle } from '../../components/ui';
import { Section } from '../../components/Shell';

/** "%84 · yüksek" with the colour of the level; the level is always written out as well. */
export function ConfidenceBadge({ c, tolDb, testId }: { c: DemoConfidence; tolDb: number; testId?: string }) {
  const T = useT().demo;
  const s = confidenceAt(c, tolDb);
  if (!s) return null;
  return (
    <span className={`conf ${s.level}`} data-testid={testId} data-level={s.level} title={T.confMeaning(Math.round(100 * s.score), tolDb)}>
      <i aria-hidden="true" />
      {T.confScore(Math.round(100 * s.score))} · {T.confLevel[s.level]}
    </span>
  );
}

/** Drawer section: the score, what it means, the bounds, and the calibration of the selected model. */
export function ConfidenceSection(props: {
  family: string;
  model: string;
  status: DemoConfidenceStatus | null;
  statusError: string | null;
  confidence: DemoConfidence | null;
  busy: boolean;
  error: string | null;
  phiDeg: number;
  tolDb: number;
  onTol: (t: number) => void;
  band: boolean;
  onBand: (on: boolean) => void;
}) {
  const T = useT().demo;
  const qc = useQueryClient();
  const [startError, setStartError] = useState<string | null>(null);
  const { status, confidence: c, tolDb } = props;
  const s = c ? confidenceAt(c, tolDb) : null;
  const job = status?.job ?? null;
  const running = job?.status === 'running';
  const enough = !!status && status.n_val_designs >= status.min_designs;
  const start = async () => {
    setStartError(null);
    try {
      await calibrateDemo(props.family, props.model);
    } catch (e) {
      setStartError(bt(e instanceof Error ? e.message : String(e)));
    }
    await qc.invalidateQueries({ queryKey: ['demo', 'confidence-status', props.family, props.model] });
  };
  const lv = c ? Math.round(100 * c.band_level) : 90;
  const head = running ? T.confRunning(job.done, job.total) : c ? <ConfidenceBadge c={c} tolDb={tolDb} /> : status?.status === 'ok' ? '…' : status ? T.confNone : undefined;
  return (
    <Section id="confidence" title={T.confidence} value={head} testId="demo-confidence">
      <div className="fieldset">
        {c && s && (
          <>
            <div data-testid="demo-conf-meaning">{T.confMeaning(Math.round(100 * s.score), tolDb)}</div>
            {c.outside.map((r) => (
              <div className="alert" key={r} data-testid={`demo-conf-outside-${r}`}>
                {T.confOutside[r]}
              </div>
            ))}
            <Field group label={T.confTol}>
              <Toggle value={String(tolDb)} onChange={(v) => props.onTol(Number(v))} options={c.prob_within.map(([t]) => ({ value: String(t), label: `${t} dB` }))} />
            </Field>
            <div className="small muted" data-testid="demo-conf-bounds">
              <div>{T.confBounds(lv)}</div>
              {c.rms_bound_db != null && <div>{T.confRms(c.rms_bound_db.toFixed(1))}</div>}
              {c.current?.rel_err_bound != null && Math.abs(c.current.phi_deg - props.phiDeg) < 0.5 && (
                <div>{T.confCurrent(props.phiDeg.toFixed(0), (100 * c.current.rel_err_bound).toFixed(0))}</div>
              )}
            </div>
            <label className="check">
              <input type="checkbox" data-testid="demo-conf-band" checked={props.band} onChange={(e) => props.onBand(e.target.checked)} />
              <span>{T.confBand(lv)}</span>
            </label>
          </>
        )}
        {props.busy && <Spinner />}
        {props.error && <div className="alert err">{props.error}</div>}
        {props.statusError && <div className="alert err">{props.statusError}</div>}
        {status && status.status !== 'ok' && !running && (
          <div className="small muted" data-testid="demo-conf-missing">
            {status.status === 'stale' ? T.confStale : T.confMissing} {enough ? '' : T.confTooFew(status.n_val_designs, status.min_designs)}
          </div>
        )}
        {status?.info && (
          <div className="small faint" data-testid="demo-conf-info">
            {T.confInfo(status.info.n_designs)} {T.confSpread[status.info.spread.kind]}
            {status.info.cross_check?.coverage_point != null &&
              ` ${T.confCheck(Math.round(100 * status.info.cross_check.level), Math.round(100 * status.info.cross_check.coverage_point))}`}
          </div>
        )}
        {running && (
          <div className="row" data-testid="demo-conf-progress">
            <progress max={job.total || 1} value={job.done} aria-label={T.confRunning(job.done, job.total)} />
            <span className="small muted">{T.confRunning(job.done, job.total)}</span>
          </div>
        )}
        {job?.status === 'failed' && <div className="alert err" data-testid="demo-conf-failed">{bt(job.error ?? '')}</div>}
        {startError && <div className="alert err">{startError}</div>}
        {status && !running && (
          <button type="button" className="btn sm" style={{ alignSelf: 'flex-start' }} data-testid="demo-conf-calibrate" disabled={!enough} title={T.confCalibrateHint} onClick={() => void start()}>
            {status.status === 'ok' ? T.confRecalibrate : T.confCalibrate}
          </button>
        )}
      </div>
    </Section>
  );
}
