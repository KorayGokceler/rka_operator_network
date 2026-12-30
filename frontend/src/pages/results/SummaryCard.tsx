import { useT } from '../../i18n';
import { fetchResultFile, urls } from '../../api/client';
import { downloadBlob, formatBytes, formatDuration, formatFrequency, formatInt, formatLength } from '../../lib/format';
import { toastError } from '../../store/ui';
import type { Job } from '../../api/types';
import { KV } from '../../components/ui';
import { wavelength } from '../../lib/rcs';
import { countExcitations } from '../../lib/angles';

const isMock = import.meta.env.VITE_MOCK === '1' || import.meta.env.VITE_MOCK === 'true';

export function JobSummary({ job }: { job: Job }) {
  const i18n = useT();
  const s = i18n.results.summary;
  const cfg = job.config;
  const N = job.mesh_info?.n_unknowns;
  return (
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
  );
}

/** Menu entries: the results bundle (with or without the geometry) and the complete result file. */
export function DownloadResult({ job }: { job: Job }) {
  const s = useT().results.summary;
  return (
    <>
      {!isMock && (
        <>
          <a className="menu-item" href={urls.bundle(job.id, true)} download data-testid="download-bundle" title={s.bundleHint}>
            {s.bundle}
          </a>
          <a className="menu-item" href={urls.bundle(job.id, false)} download data-testid="download-bundle-bare" title={s.bundleBareHint}>
            {s.bundleBare}
          </a>
        </>
      )}
      <a
        className="menu-item"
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
        {s.download}
      </a>
    </>
  );
}
