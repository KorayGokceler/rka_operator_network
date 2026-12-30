/** Sources of data sets in the left drawer: folders of this computer and Google Drive. */
import { useEffect, useRef, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { bt, useT } from '../i18n';
import { addFolder, cancelDrive, connectDrive, driveBusy, removeFolder, setDriveClient, useBrowse, useLibrary } from '../api/library';
import { desktop } from '../lib/desktop';
import { formatBytes } from '../lib/format';
import { Icon } from './Shell';
import { Loading, ProgressBar, Spinner } from './ui';

/** The last two parts of a path; the whole path is in the tooltip. */
export const shortPath = (p: string): string => {
  const parts = p.split(/[\\/]/).filter(Boolean);
  return parts.length > 2 ? `…/${parts.slice(-2).join('/')}` : p;
};

export function LibrarySources() {
  const i18n = useT();
  const T = i18n.library;
  const qc = useQueryClient();
  const lib = useLibrary();
  const [picking, setPicking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [setup, setSetup] = useState(false);
  const file = useRef<HTMLInputElement>(null);
  const drive = lib.data?.drive;
  const busy = driveBusy(drive);
  // finished downloads are new data sets
  const was = useRef(false);
  useEffect(() => {
    if (was.current && !busy) void qc.invalidateQueries({ queryKey: ['datasets'] });
    was.current = busy;
  }, [busy, qc]);
  const act = async (fn: () => Promise<unknown>) => {
    setError(null);
    try {
      await fn();
      await Promise.all([qc.invalidateQueries({ queryKey: ['library'] }), qc.invalidateQueries({ queryKey: ['datasets'] })]);
      return true;
    } catch (e) {
      setError(bt((e as Error).message));
      return false;
    }
  };
  const connect = () => {
    const app = desktop();
    if (app) {
      void act(async () => app.open_url((await connectDrive()).url)); // the browser of the user, not the window of the application
      return;
    }
    // opened before the request: browsers block windows that open later than the click
    const w = window.open('', '_blank');
    void act(async () => {
      try {
        const { url } = await connectDrive();
        if (w) {
          w.opener = null;
          w.location.href = url;
        } else window.location.assign(url);
      } catch (e) {
        w?.close();
        throw e;
      }
    });
  };
  const gb = (d: { done_bytes: number; size_bytes: number; bytes_per_s: number | null }) =>
    `${formatBytes(d.done_bytes)} / ${formatBytes(d.size_bytes)}${d.bytes_per_s ? ` · ${formatBytes(d.bytes_per_s)}/${i18n.units.s}` : ''}`;

  return (
    <div className="fieldset" data-testid="library">
      <ul className="lib-list">
        {lib.data?.folders.map((f) => (
          <li key={f.path} data-testid="library-folder">
            <div>
              <div className="lib-path" title={f.path}>
                {f.own ? T.own : shortPath(f.path)}
              </div>
              <div className={`small ${f.exists || f.own ? 'muted' : 'warn-text'}`}>
                {f.exists || f.own ? `${T.files(f.n_files)}${f.n_files ? ` · ${formatBytes(f.size_bytes)}` : ''}` : T.missing}
              </div>
            </div>
            {f.removable && (
              <button type="button" className="icon-btn" aria-label={`${T.remove}: ${f.path}`} title={T.removeHint} onClick={() => void act(() => removeFolder(f.path))}>
                <Icon name="close" size={14} />
              </button>
            )}
          </li>
        ))}
      </ul>
      {error && (
        <div className="alert err" role="alert">
          {error}
        </div>
      )}
      {picking ? (
        <FolderPicker onCancel={() => setPicking(false)} onPick={(p) => void act(() => addFolder(p)).then((ok) => ok && setPicking(false))} />
      ) : (
        <div className="row wrap">
          <button type="button" className="btn sm" data-testid="library-add" onClick={() => setPicking(true)}>
            {T.add}
          </button>
          <button type="button" className="btn sm" data-testid="library-drive" disabled={!drive || busy} onClick={() => (drive?.configured ? connect() : setSetup((x) => !x))}>
            {T.drive}
          </button>
        </div>
      )}
      {setup && !drive?.configured && (
        <div className="stack small" style={{ gap: 8 }} data-testid="library-drive-setup">
          <div className="muted">{T.driveSetup}</div>
          <input
            ref={file}
            type="file"
            accept=".json,application/json"
            hidden
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void f.text().then((text) => act(() => setDriveClient(text)));
              e.target.value = '';
            }}
          />
          <button type="button" className="btn sm" style={{ alignSelf: 'flex-start' }} onClick={() => file.current?.click()}>
            {T.driveClient}
          </button>
        </div>
      )}
      {drive?.configured && !busy && !drive.downloads.length && <div className="small muted">{T.driveHint}</div>}
      {drive?.sign_in === 'waiting' && (
        <div className="row small">
          <Spinner /> <span>{T.waiting}</span>
          <button type="button" className="btn sm" onClick={() => void act(cancelDrive)}>
            {i18n.common.cancel}
          </button>
        </div>
      )}
      {drive?.sign_in === 'failed' && drive.error && <div className="alert err">{bt(drive.error)}</div>}
      {drive?.downloads.map((d) => (
        <div key={d.id} className="stack small" style={{ gap: 4 }} data-testid="library-download">
          <div className="lib-path" title={d.name}>
            {d.name}
          </div>
          {(d.state === 'running' || d.state === 'queued') && <ProgressBar label={i18n.a11y.download} fraction={d.size_bytes ? d.done_bytes / d.size_bytes : 0} />}
          <div className={d.state === 'failed' ? 'warn-text' : 'muted'}>{d.state === 'failed' ? bt(d.error ?? '') : d.state === 'running' ? gb(d) : T.states[d.state]}</div>
        </div>
      ))}
      {drive?.downloads.some((d) => d.state === 'running') && (
        <button type="button" className="btn sm" style={{ alignSelf: 'flex-start' }} onClick={() => void act(cancelDrive)}>
          {T.stop}
        </button>
      )}
    </div>
  );
}

/** Shortcuts of the folder picker: home folders first, system and mounted locations last (else as given). */
export function sortPlaces(places: string[]): string[] {
  const rank = (p: string) => (/^(\/home\/|\/Users\/|[A-Za-z]:[\\/]Users[\\/])/.test(p) ? 0 : /^\/(mnt|media|run|var|opt|srv|tmp)(\/|$)/.test(p) ? 2 : 1);
  return [...places].sort((a, b) => rank(a) - rank(b));
}

function FolderPicker(props: { onPick: (path: string) => void; onCancel: () => void }) {
  const i18n = useT();
  const T = i18n.library;
  const [path, setPath] = useState<string | null>(null);
  const [text, setText] = useState('');
  const b = useBrowse(path, true);
  useEffect(() => {
    if (b.data) setText(b.data.path);
  }, [b.data]);
  const join = (base: string, name: string) => (base.endsWith('/') || base.endsWith('\\') ? base + name : `${base}${base.includes('\\') ? '\\' : '/'}${name}`);
  return (
    <div className="lib-pick" data-testid="library-picker">
      <form
        onSubmit={(e) => {
          e.preventDefault();
          setPath(text);
        }}
      >
        <input type="text" aria-label={T.path} value={text} onChange={(e) => setText(e.target.value)} />
      </form>
      <div className="lib-dir">
        {b.isLoading && <Loading />}
        {b.error && <div className="alert err">{bt((b.error as Error).message)}</div>}
        {b.data && (
          <>
            {b.data.parent && (
              <button type="button" className="menu-item" onClick={() => setPath(b.data!.parent)}>
                ‹ {T.up}
              </button>
            )}
            {b.data.places.length > 1 &&
              sortPlaces(b.data.places.filter((p) => p !== b.data!.path)).map((p) => (
                <button key={p} type="button" className="menu-item muted" onClick={() => setPath(p)}>
                  {p}
                </button>
              ))}
            {b.data.folders.map((f) => (
              <button key={f} type="button" className="menu-item" onClick={() => setPath(join(b.data!.path, f))}>
                {f}
              </button>
            ))}
            {b.data.files.map((f) => (
              <div key={f.name} className="lib-file small">
                {f.name} · {formatBytes(f.size_bytes)}
              </div>
            ))}
            {!b.data.folders.length && !b.data.files.length && <div className="lib-file small muted">{T.empty}</div>}
          </>
        )}
      </div>
      <div className="row">
        <button type="button" className="btn sm primary" data-testid="library-pick" disabled={!b.data} onClick={() => props.onPick(b.data!.path)}>
          {T.pick}
        </button>
        <button type="button" className="btn sm" onClick={props.onCancel}>
          {i18n.common.cancel}
        </button>
      </div>
    </div>
  );
}
