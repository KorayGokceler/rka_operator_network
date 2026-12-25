import { useT } from '../../i18n';
import { fetchResultFile, urls } from '../../api/client';
import { downloadBlob } from '../../lib/format';
import { toastError } from '../../store/ui';
import type { Job } from '../../api/types';
import { KV, Panel } from '../../components/ui';
import { formatBytes, formatDuration, formatFrequency, formatInt, formatLength } from '../../lib/format';
import { wavelength } from '../../lib/rcs';
import { countExcitations } from '../../lib/angles';

const isMock = import.meta.env.VITE_MOCK === '1' || import.meta.env.VITE_MOCK === 'true';

export function SummaryCard({ job }: { job: Job }) {
  const i18n = useT();
  const s = i18n.results.summary;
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
            [s.mode, cfg.excitation.mode === 'monostatic' ? i18n.setup.monostatic : i18n.setup.bistatic],
            [s.excitations, formatInt(countExcitations(cfg.excitation))],
            [s.totalTime, formatDuration(job.summary?.seconds)],
            [s.peakMemory, formatBytes(job.summary?.peak_memory_bytes)],
          ]}
        />
        <a
          className="btn primary block"
          href={urls.download(job.id)}
          download
          data-testid="download-h5"
          onClick={
            isMock
              ? (e) => {
                  e.preventDefault();
                  fetchResultFile(job.id).then((b) => downloadBlob(b, `${job.id}.h5`), toastError);
                }
              : undefined
          }
        >
          ⬇ {s.download}
        </a>
      </div>
    </Panel>
  );
}
