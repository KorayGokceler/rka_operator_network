import { useState } from 'react';
import { LANG_NAMES, LANGS, useLang, useT, type Lang } from '../i18n';
import { downloadReport, logoJpeg, type ReportTarget } from '../lib/report';
import { toastError, usePrefs } from '../store/ui';
import { Menu } from './Shell';
import { Check, Field, FileInput, Spinner, Toggle } from './ui';

const isMock = import.meta.env.VITE_MOCK === '1' || import.meta.env.VITE_MOCK === 'true';

/** The button that writes a PDF report: who it is from, the language, and whether the geometry is shown. */
export function ReportMenu({ target, text }: { target: ReportTarget; text?: string }) {
  const T = useT().report;
  const ui = useLang((s) => s.lang);
  const [own, setLang] = useState<Lang | null>(null);
  const lang = own ?? ui;
  const { reportOrganisation: organisation, reportLogo: logo, setReportHead } = usePrefs();
  const [geometry, setGeometry] = useState(true);
  const [busy, setBusy] = useState(false);
  if (isMock) return null;
  const pick = (f: File | null) => {
    if (f) logoJpeg(f).then((jpeg) => setReportHead(organisation, jpeg), () => toastError(new Error(T.badLogo)));
  };
  const write = async () => {
    setBusy(true);
    try {
      await downloadReport(target, { lang, organisation, logo, geometry });
    } catch (e) {
      toastError(e);
    } finally {
      setBusy(false);
    }
  };
  return (
    <Menu label={T.title} text={text ?? T.title} testId="report-menu">
      <Field label={T.organisation} hint={T.organisationHint}>
        <input type="text" maxLength={120} value={organisation} onChange={(e) => setReportHead(e.target.value, logo)} data-testid="report-organisation" />
      </Field>
      <Field group label={T.logo}>
        {logo ? (
          <span className="row">
            <img src={`data:image/jpeg;base64,${logo}`} alt={T.logo} style={{ maxHeight: 32, maxWidth: 150 }} />
            <button type="button" className="btn sm ghost" onClick={() => setReportHead(organisation, null)}>
              {T.removeLogo}
            </button>
          </span>
        ) : (
          <FileInput label={T.logo} accept="image/*" file={null} onFile={pick} />
        )}
      </Field>
      <Field group label={T.language}>
        <Toggle<Lang> value={lang} onChange={setLang} options={LANGS.map((value) => ({ value, label: LANG_NAMES[value] }))} />
      </Field>
      <Check checked={geometry} onChange={setGeometry}>
        {T.geometry}
      </Check>
      <div className="small muted">{T.hint}</div>
      <button type="button" className="btn primary block" disabled={busy} onClick={() => void write()} data-testid="report-download">
        {busy && <Spinner />} {T.download}
      </button>
    </Menu>
  );
}
