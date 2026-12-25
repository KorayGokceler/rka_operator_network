import { useMemo, useRef, useState } from 'react';
import { useQueries, useQuery } from '@tanstack/react-query';
import type { Data, Layout } from 'plotly.js';
import { useT } from '../../i18n';
import { rcsQueryOptions } from '../../api/hooks';
import { getMieBistatic, getMieMonostatic } from '../../api/client';
import type { Polarization, RcsResponse } from '../../api/types';
import { Check, Field, Loading, NumInput, Panel, Toggle } from '../../components/ui';
import { PLOT_COLORS, PlotlyChart, type PlotlyHandle } from '../../charts/PlotlyChart';
import { useUi } from '../../store/ui';
import {
  COMBOS,
  buildCsv,
  comboKey,
  diffAgainst,
  effectiveAxis,
  monostaticCutQuery,
  seriesFromResponse,
  sweepKind,
  uniqueSorted,
  valueAt,
  type AxisKind,
  type RcsSeries,
} from '../../lib/rcsSeries';
import { expandAngleSpec, incidenceAngles } from '../../lib/angles';
import { downloadBlob, formatNumber } from '../../lib/format';
import { polPairLabel } from '../../lib/rcs';
import { sphereRadiusFromGeometry, type TabProps } from './common';

function useRcsSeries(props: TabProps, selected: string[], cutQuery: { excitation_phi_deg?: number; excitation_theta_deg?: number }, incIdx: number) {
  const { job } = props;
  const mono = job.config.excitation.mode === 'monostatic';
  const queries = useQueries({
    queries: selected.map((k) => {
      const [rx, tx] = k.split('_') as [Polarization, Polarization];
      return rcsQueryOptions(job.id, { tx, rx, ...(mono ? cutQuery : { incidence_index: incIdx }) });
    }),
  });
  const loading = queries.some((q) => q.isLoading);
  const data = queries.map((q) => q.data).filter((d): d is RcsResponse => !!d);
  return { loading, data };
}

export function RcsTab(props: TabProps) {
  const i18n = useT();
  const { job, geometry } = props;
  const cfg = job.config;
  const theme = useUi((s) => s.theme);
  const mono = cfg.excitation.mode === 'monostatic';
  const txPols = cfg.excitation.polarizations;
  const thetas = useMemo(() => uniqueSorted(expandAngleSpec(cfg.excitation.theta_deg)), [cfg]);
  const phis = useMemo(() => uniqueSorted(expandAngleSpec(cfg.excitation.phi_deg)), [cfg]);
  const incs = useMemo(() => incidenceAngles(cfg.excitation.theta_deg, cfg.excitation.phi_deg), [cfg]);
  const obsPhis = useMemo(
    () => (cfg.observation ? uniqueSorted(expandAngleSpec(cfg.observation.phi_deg)) : []),
    [cfg],
  );
  const obsThetas = useMemo(
    () => (cfg.observation ? uniqueSorted(expandAngleSpec(cfg.observation.theta_deg)) : []),
    [cfg],
  );
  // swept variable, decided from the angle sets: θ sweep, φ sweep, or a θ×φ grid (user picks axis + cut)
  const kind = mono ? sweepKind(thetas, phis) : sweepKind(obsThetas, obsPhis);
  const [axisPref, setAxisPref] = useState<AxisKind>('theta');
  const axis = effectiveAxis(kind, axisPref);
  const [thetaCut, setThetaCut] = useState<number | undefined>(thetas[0]);
  const [obsThetaCut, setObsThetaCut] = useState<number | undefined>(obsThetas[0]);

  const available = COMBOS.filter((c) => txPols.includes(c.tx));
  const [selected, setSelected] = useState<string[]>(() =>
    available.filter((c) => c.rx === c.tx).map((c) => comboKey(c.rx, c.tx)),
  );
  const [view, setView] = useState<'cartesian' | 'polar'>('cartesian');
  const [phiCut, setPhiCut] = useState<number | undefined>(phis[0]);
  const [incIdx, setIncIdx] = useState(0);
  const [obsPhiCut, setObsPhiCut] = useState<number | undefined>(obsPhis[0]);
  const [hover, setHover] = useState<number | null>(null);
  const chartRef = useRef<PlotlyHandle>(null);

  const geoRadius = sphereRadiusFromGeometry(geometry);
  const [refOn, setRefOn] = useState(false);
  const [radius, setRadius] = useState<number>(geoRadius ?? 1);

  const cutQuery = useMemo(() => monostaticCutQuery(axis, thetas, phis, thetaCut, phiCut), [axis, thetas, phis, thetaCut, phiCut]);
  const { loading, data } = useRcsSeries(props, selected, cutQuery, incIdx);
  const series: RcsSeries[] = useMemo(
    () =>
      data
        .map((d) =>
          seriesFromResponse(
            d,
            mono
              ? { axis } // the backend already returned the requested cut
              : { axis, phi: kind === 'grid' && axis === 'theta' ? obsPhiCut : undefined, theta: kind === 'grid' && axis === 'phi' ? obsThetaCut : undefined },
          ),
        )
        .sort((a, b) => COMBOS.findIndex((c) => comboKey(c.rx, c.tx) === a.key) - COMBOS.findIndex((c) => comboKey(c.rx, c.tx) === b.key)),
    [data, mono, axis, kind, obsPhiCut, obsThetaCut],
  );
  const xLabel = mono
    ? axis === 'phi' ? i18n.results.rcs.axisIncAnglePhi : i18n.results.rcs.axisIncAngle
    : axis === 'phi' ? i18n.results.rcs.axisObsAnglePhi : i18n.results.rcs.axisObsAngle;

  /* ---- Mie reference ---- */
  const xs = useMemo(() => series[0]?.x ?? [], [series]);
  const refEnabled = refOn && radius > 0 && xs.length > 0 && (mono || axis === 'theta');
  const obsTheta = useMemo(() => (cfg.observation ? expandAngleSpec(cfg.observation.theta_deg) : []), [cfg]);
  const mie = useQuery({
    queryKey: ['mie', mono, radius, cfg.frequency_hz, obsTheta[0], obsTheta[obsTheta.length - 1], obsTheta.length, obsPhiCut ?? 0],
    queryFn: async () => {
      if (mono) {
        const m = await getMieMonostatic(radius, cfg.frequency_hz);
        return { kind: 'mono' as const, db: m.sigma_dbsm };
      }
      const n = obsTheta.length;
      const step = n > 1 ? (obsTheta[n - 1] - obsTheta[0]) / (n - 1) : 1;
      const m = await getMieBistatic(radius, cfg.frequency_hz, obsPhiCut ?? 0, obsTheta[0], obsTheta[n - 1], step);
      return { kind: 'bi' as const, theta: m.theta_deg, tt: m.sigma_theta_theta_dbsm, pp: m.sigma_phi_phi_dbsm };
    },
    enabled: refEnabled,
    staleTime: Infinity,
  });

  const refSeries = useMemo(() => {
    if (!refEnabled || !mie.data) return [];
    const m = mie.data;
    const out: { key: string; label: string; x: number[]; dbsm: number[] }[] = [];
    if (m.kind === 'mono') {
      out.push({ key: 'mie', label: i18n.results.rcs.reference.label, x: xs, dbsm: xs.map(() => m.db) });
    } else {
      for (const s of series) {
        if (s.rx === 'theta' && s.tx === 'theta') out.push({ key: s.key, label: `${i18n.results.rcs.reference.label} θθ`, x: m.theta, dbsm: m.tt });
        if (s.rx === 'phi' && s.tx === 'phi') out.push({ key: s.key, label: `${i18n.results.rcs.reference.label} φφ`, x: m.theta, dbsm: m.pp });
      }
    }
    return out;
  }, [refEnabled, mie.data, series, xs, i18n]);

  const diffs = useMemo(() => {
    if (!refSeries.length) return [];
    const res: { label: string; x: number[]; stats: ReturnType<typeof diffAgainst>; color: number }[] = [];
    for (const s of series) {
      if (s.rx !== s.tx) continue;
      const r = mie.data?.kind === 'mono' ? refSeries[0] : refSeries.find((q) => q.key === s.key);
      if (!r) continue;
      res.push({ label: s.label, x: s.x, stats: diffAgainst(s.x, s.dbsm, r.x, r.dbsm), color: COMBOS.findIndex((c) => comboKey(c.rx, c.tx) === s.key) });
    }
    return res;
  }, [refSeries, series, mie.data]);

  /* ---- chart data ---- */
  const colors = PLOT_COLORS[theme];
  const colorOf = (key: string) => colors.series[Math.max(0, COMBOS.findIndex((c) => comboKey(c.rx, c.tx) === key)) % colors.series.length];

  const plot = useMemo(() => {
    const data: Data[] = [];
    const allDb: number[] = [];
    for (const s of series) {
      allDb.push(...s.dbsm.filter((v) => v > -399));
      if (view === 'cartesian') {
        data.push({ x: s.x, y: s.dbsm, type: 'scatter', mode: 'lines', name: s.label, line: { color: colorOf(s.key), width: 2 }, hovertemplate: `%{y:.2f} dBsm` });
      } else {
        data.push({ theta: s.x, r: s.dbsm, type: 'scatterpolar', mode: 'lines', name: s.label, line: { color: colorOf(s.key), width: 2 }, hovertemplate: `%{theta:.1f}°: %{r:.2f} dBsm` } as Data);
      }
    }
    for (const r of refSeries) {
      const col = r.key === 'mie' ? colors.ref : colorOf(r.key);
      if (view === 'cartesian') {
        data.push({ x: r.x, y: r.dbsm, type: 'scatter', mode: 'lines', name: r.label, line: { color: col, width: 1.8, dash: 'dash' }, hovertemplate: `%{y:.2f} dBsm` });
      } else {
        data.push({ theta: r.x, r: r.dbsm, type: 'scatterpolar', mode: 'lines', name: r.label, line: { color: col, width: 1.6, dash: 'dash' } } as Data);
      }
    }
    const hi = allDb.length ? Math.ceil((Math.max(...allDb) + 1) / 5) * 5 : 0;
    const lo = allDb.length ? Math.max(Math.floor(Math.min(...allDb) / 10) * 10, hi - 80) : -60;
    let layout: Partial<Layout>;
    if (view === 'cartesian') {
      layout = {
        xaxis: { title: { text: xLabel }, zeroline: false },
        yaxis: { title: { text: i18n.results.rcs.axisDbsm }, range: [lo, hi], zeroline: false },
        hovermode: 'x unified',
      };
    } else {
      const maxAng = Math.max(...series.flatMap((s) => s.x), 0);
      layout = {
        polar: {
          bgcolor: 'rgba(0,0,0,0)',
          radialaxis: { range: [lo, hi], gridcolor: colors.grid, linecolor: colors.grid, tickfont: { color: colors.dim, size: 10 }, ticksuffix: ' dB' },
          // θ sweeps: half disc with θ = 0 at the top; φ (azimuth) sweeps: full circle, φ = 0 at 3 o'clock, counter-clockwise
          angularaxis:
            axis === 'phi'
              ? { direction: 'counterclockwise', rotation: 0, gridcolor: colors.grid, linecolor: colors.grid, tickfont: { color: colors.dim, size: 10 } }
              : { direction: 'clockwise', rotation: 90, gridcolor: colors.grid, linecolor: colors.grid, tickfont: { color: colors.dim, size: 10 } },
          // plotly sectors are absolute (counter-clockwise from 3 o'clock): [-90, 90] is the right half-disc
          sector: axis === 'phi' ? [0, 360] : maxAng <= 180.001 ? [-90, 90] : [0, 360],
        },
        margin: { l: 40, r: 40, t: 20, b: 50 },
      } as Partial<Layout>;
    }
    return { data, layout };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [series, refSeries, view, theme, xLabel, axis, i18n]);

  const diffPlot = useMemo(() => {
    const data: Data[] = diffs.map((d) => ({
      x: d.x,
      y: d.stats.diff,
      type: 'scatter',
      mode: 'lines',
      name: `${i18n.results.rcs.reference.diff} ${d.label}`,
      line: { color: colors.series[d.color % colors.series.length], width: 1.6 },
    }));
    const all = diffs.flatMap((d) => d.stats.diff.filter((v) => Number.isFinite(v)));
    const lim = Math.max(0.5, ...all.map((v) => Math.abs(v)) , 0) * 1.15;
    const layout: Partial<Layout> = {
      xaxis: { title: { text: xLabel } },
      yaxis: { title: { text: i18n.results.rcs.reference.diffAxis }, zeroline: true, range: [-lim, lim] },
      margin: { l: 62, r: 18, t: 10, b: 44 },
      showlegend: false,
    };
    return { data, layout };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [diffs, theme, xLabel, i18n]);

  const toggleCombo = (k: string) =>
    setSelected((s) => (s.includes(k) ? s.filter((x) => x !== k) : [...s, k]));

  const exportCsv = () => {
    const ref = refSeries.length ? refSeries[0] : null;
    const csv = buildCsv(axis === 'phi' ? 'phi_deg' : 'theta_deg', series, ref ? { label: 'mie_dbsm', x: ref.x, dbsm: ref.dbsm } : null);
    downloadBlob(new Blob([csv], { type: 'text/csv;charset=utf-8' }), `rcs_${job.id}.csv`);
  };

  const hoverRows = hover === null ? [] : series.map((s) => ({ s, v: valueAt(s, hover) }));

  return (
    <div className="stack">
      <Panel>
        <div className="row wrap" style={{ gap: 18, alignItems: 'flex-end' }}>
          <Field group label={i18n.results.rcs.polarization}>
            <div className="chips" data-testid="pol-chips">
              {COMBOS.map((c) => {
                const k = comboKey(c.rx, c.tx);
                const ok = txPols.includes(c.tx);
                const on = selected.includes(k);
                return (
                  <button key={k} className={`chip ${on ? 'on' : ''}`} disabled={!ok} onClick={() => toggleCombo(k)} aria-pressed={on} title={i18n.results.rcs.polarizationHint}>
                    <span className="sw" style={{ background: on ? colorOf(k) : undefined }} />
                    σ {polPairLabel(c.rx, c.tx)}
                  </button>
                );
              })}
            </div>
          </Field>
          <Field group label={i18n.results.rcs.view}>
            <Toggle value={view} onChange={setView} options={[{ value: 'cartesian', label: i18n.results.rcs.cartesian }, { value: 'polar', label: i18n.results.rcs.polar }]} />
          </Field>
          {kind === 'grid' && (
            <Field group label={i18n.results.rcs.sweepAxis}>
              <Toggle value={axisPref} onChange={setAxisPref} options={[{ value: 'theta', label: 'θ' }, { value: 'phi', label: 'φ' }]} />
            </Field>
          )}
          {mono && kind === 'grid' && axis === 'theta' && (
            <Field label={i18n.results.rcs.phiCut}>
              <select value={phiCut} aria-label={i18n.results.rcs.phiCut} onChange={(e) => setPhiCut(Number(e.target.value))}>
                {phis.map((p) => (
                  <option key={p} value={p}>
                    φ = {p}°
                  </option>
                ))}
              </select>
            </Field>
          )}
          {mono && kind === 'grid' && axis === 'phi' && (
            <Field label={i18n.results.rcs.thetaCut}>
              <select value={thetaCut} aria-label={i18n.results.rcs.thetaCut} onChange={(e) => setThetaCut(Number(e.target.value))}>
                {thetas.map((t) => (
                  <option key={t} value={t}>
                    θ = {t}°
                  </option>
                ))}
              </select>
            </Field>
          )}
          {!mono && incs.length > 1 && (
            <Field label={i18n.results.rcs.incidence}>
              <select value={incIdx} aria-label={i18n.results.rcs.incidence} onChange={(e) => setIncIdx(Number(e.target.value))}>
                {incs.slice(0, 500).map((a) => (
                  <option key={a.index} value={a.index}>
                    θi={a.theta_deg}°, φi={a.phi_deg}°
                  </option>
                ))}
              </select>
            </Field>
          )}
          {!mono && kind === 'grid' && axis === 'theta' && (
            <Field label={i18n.results.rcs.phiCut}>
              <select value={obsPhiCut} aria-label={i18n.results.rcs.phiCut} onChange={(e) => setObsPhiCut(Number(e.target.value))}>
                {obsPhis.map((p) => (
                  <option key={p} value={p}>
                    φ = {p}°
                  </option>
                ))}
              </select>
            </Field>
          )}
          {!mono && kind === 'grid' && axis === 'phi' && (
            <Field label={i18n.results.rcs.thetaCut}>
              <select value={obsThetaCut} aria-label={i18n.results.rcs.thetaCut} onChange={(e) => setObsThetaCut(Number(e.target.value))}>
                {obsThetas.map((t) => (
                  <option key={t} value={t}>
                    θ = {t}°
                  </option>
                ))}
              </select>
            </Field>
          )}
          <span className="spacer" />
          <button className="btn" onClick={exportCsv} disabled={!series.length}>
            {i18n.results.rcs.exportCsv}
          </button>
          <button className="btn" onClick={() => void chartRef.current?.toPng(`rcs_${job.id}`)} disabled={!series.length}>
            {i18n.results.rcs.exportPng}
          </button>
        </div>
      </Panel>

      <Panel noBody>
        <div className="panel-body tight">
          {selected.length === 0 ? (
            <div className="empty">{i18n.results.rcs.noSeries}</div>
          ) : loading && series.length === 0 ? (
            <Loading text={i18n.results.rcs.loading} />
          ) : (
            <PlotlyChart ref={chartRef} data={plot.data} layout={plot.layout} height={view === 'polar' ? 470 : 400} onHover={(h) => setHover(h ? h.x : null)} testId="rcs-chart" />
          )}
        </div>
        <div className="panel-body row wrap small" style={{ borderTop: '1px solid var(--border)', minHeight: 44, gap: 18 }} data-testid="rcs-readout">
          <span className="muted">{i18n.results.rcs.hover}:</span>
          {hover === null ? (
            <span className="faint">{i18n.results.rcs.hoverEmpty}</span>
          ) : (
            <>
              <span className="mono">
                {axis === 'phi' ? 'φ' : 'θ'} = {formatNumber(hover, 4)}°
              </span>
              {hoverRows.map(({ s, v }) => (
                <span key={s.key} className="mono" style={{ color: colorOf(s.key) }}>
                  {s.label}: {v ? `${v.dbsm.toFixed(2)} dBsm (${formatNumber(v.sigma, 3)} m²)` : '—'}
                </span>
              ))}
            </>
          )}
        </div>
      </Panel>

      <Panel title={i18n.results.rcs.reference.title} actions={<Check checked={refOn} onChange={setRefOn}>{i18n.results.rcs.reference.mie}</Check>}>
        <div className="stack" style={{ gap: 12 }}>
          <div className="row wrap" style={{ gap: 18, alignItems: 'flex-end' }}>
            <Field label={i18n.results.rcs.reference.radius} hint={geoRadius ? `${i18n.results.rcs.reference.fromGeometry}: ${geoRadius} m` : undefined}>
              <div style={{ width: 140 }}>
                <NumInput aria-label={i18n.results.rcs.reference.radius} value={radius} onChange={setRadius} step={0.1} min={0} disabled={!refOn} />
              </div>
            </Field>
            {refOn && diffs.length > 0 && (
              <div className="row wrap small" style={{ gap: 18 }} data-testid="diff-stats">
                {diffs.map((d) => (
                  <span key={d.label} className="mono">
                    {d.label}: {i18n.results.rcs.reference.rmse} {d.stats.rms.toFixed(2)} dB · {i18n.results.rcs.reference.maxdiff} {d.stats.maxAbs.toFixed(2)} dB
                  </span>
                ))}
              </div>
            )}
          </div>
          {refOn && !mono && (incs[incIdx]?.theta_deg ?? 0) !== 0 && <div className="alert">{i18n.results.rcs.reference.noteBistatic}</div>}
          {refOn && !mono && axis === 'phi' && <div className="alert">{i18n.results.rcs.reference.noPhiAxis}</div>}
          {refOn && series.some((s) => s.rx !== s.tx) && !series.some((s) => s.rx === s.tx) && <div className="alert info">{i18n.results.rcs.reference.onlyCo}</div>}
          {refOn && mie.isLoading && <Loading text={i18n.results.rcs.reference.loading} />}
          {refOn && diffs.length > 0 && <PlotlyChart data={diffPlot.data} layout={diffPlot.layout} height={200} testId="diff-chart" />}
        </div>
      </Panel>
    </div>
  );
}
