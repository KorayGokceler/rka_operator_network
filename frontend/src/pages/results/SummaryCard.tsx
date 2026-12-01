import { tr } from '../../i18n/tr';
import { urls } from '../../api/client';
import type { Job } from '../../api/types';
import { KV, Panel } from '../../components/ui';
import { formatBytes, formatDuration, formatFrequency, formatInt, formatLength } from '../../lib/format';
import { wavelength } from '../../lib/rcs';
import { countExcitations } from '../../lib/angles';

export function SummaryCard({ job }: { job: Job }) {
  const s = tr.results.summary;
  const cfg = job.config;
  const N = job.mesh_info?.n_unknowns;
  return (
    <Panel title={s.title}>
      <div className="stack" style={{ gap: 12 }}>
        <KV
          items={[
            [s.frequency, formatFrequency(cfg.frequency_hz)],
            [s.wavelength, formatLength(wavelength(cfg.frequency_hz))],
            [s.unknowns, N ? formatInt(N) : '—'],
            [s.method, job.setup_info ? (job.setup_info.method === 'mlfma' ? 'MLFMA' : 'MoM') : '—'],
            [s.formulation, job.setup_info?.formulation ?? '—'],
            [s.mode, cfg.excitation.mode === 'monostatic' ? tr.setup.monostatic : tr.setup.bistatic],
            [s.excitations, formatInt(countExcitations(cfg.excitation))],
            [s.totalTime, formatDuration(job.summary?.seconds)],
            [s.peakMemory, formatBytes(job.summary?.peak_memory_bytes)],
          ]}
        />
        <a className="btn primary block" href={urls.download(job.id)} download data-testid="download-h5">
          ⬇ {s.download}
        </a>
      </div>
    </Panel>
  );
}
