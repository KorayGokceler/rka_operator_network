import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { tr } from "../i18n/tr";
import { useDatasetDesigns, useDatasets, useImportDataset } from "../api/hooks";
import type { DatasetDesign } from "../api/types";
import { Check, Empty, Loading, Panel } from "../components/ui";
import { formatBytes, formatFrequency, formatInt } from "../lib/format";

const t = tr.dataset;

/** Shards of the dataset folders (e.g. a Google Drive folder mounted in Colab) -> completed jobs in the UI. */
export default function DatasetPage() {
  const ds = useDatasets();
  const [file, setFile] = useState<string | null>(null);
  const [filter, setFilter] = useState("");
  const designs = useDatasetDesigns(file);
  const [split, setSplit] = useState("all");
  const [picked, setPicked] = useState<string[]>([]);
  const [freqs, setFreqs] = useState<number[]>([]);
  const [model, setModel] = useState("");
  const imp = useImportDataset();

  const files = useMemo(
    () =>
      (ds.data?.files ?? []).filter(
        (f) => !filter || f.name.toLowerCase().includes(filter.toLowerCase()),
      ),
    [ds.data, filter],
  );
  const rows: DatasetDesign[] = useMemo(
    () => designs.data?.designs ?? [],
    [designs.data],
  );
  const splits = useMemo(
    () => Array.from(new Set(rows.map((r) => r.split))).sort(),
    [rows],
  );
  const shown = rows.filter((r) => split === "all" || r.split === split);
  const fq = rows[0]?.frequencies_hz ?? [];

  // a new file: pick its only design, and the middle frequency (a large design is ~100 MB per frequency)
  useEffect(() => {
    if (!designs.data) return;
    const r = designs.data.designs;
    setPicked(r.length === 1 ? [r[0].id] : []);
    const n = r[0]?.frequencies_hz.length ?? 0;
    setFreqs(n ? [Math.floor((n - 1) / 2)] : []);
    setSplit("all");
    imp.reset();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [designs.data?.file]);

  const toggle = (id: string, on: boolean) =>
    setPicked((p) => (on ? [...p, id] : p.filter((x) => x !== id)));
  const toggleFreq = (i: number) =>
    setFreqs((f) =>
      f.includes(i)
        ? f.filter((x) => x !== i)
        : [...f, i].sort((a, b) => a - b),
    );
  const run = () =>
    file &&
    imp.mutate({
      file,
      designs: picked,
      freq_indices: freqs.length === fq.length ? null : freqs,
      model: model || null,
    });

  return (
    <>
      <div className="page-title">
        <h1>{t.title}</h1>
        <span className="spacer" />
        <button
          className="btn"
          onClick={() => ds.refetch()}
          disabled={ds.isFetching}
        >
          {t.refresh}
        </button>
      </div>
      <p
        className="muted"
        style={{ marginTop: -6, marginBottom: 14, maxWidth: 900 }}
      >
        {t.intro}
      </p>
      <div className="grid-results">
        <div className="stack">
          <Panel title={t.files}>
            {ds.isLoading && <Loading />}
            {ds.error && (
              <div className="alert err">{(ds.error as Error).message}</div>
            )}
            {ds.data && (
              <div className="stack" style={{ gap: 8 }}>
                <div className="small muted">
                  {t.folders}:
                  {ds.data.roots.length === 0 && <div>{t.noFolders}</div>}
                  {ds.data.roots.map((r) => (
                    <div
                      key={r.path}
                      className="mono"
                      style={{ wordBreak: "break-all" }}
                    >
                      {r.path}{" "}
                      {!r.exists && (
                        <span className="badge failed">{t.folderMissing}</span>
                      )}
                    </div>
                  ))}
                </div>
                {ds.data.files.length > 8 && (
                  <input
                    placeholder="shard_000…"
                    value={filter}
                    onChange={(e) => setFilter(e.target.value)}
                  />
                )}
                {ds.data.files.length === 0 && <Empty>{t.noFiles}</Empty>}
                <div style={{ maxHeight: 520, overflowY: "auto" }}>
                  {files.map((f) => (
                    <button
                      key={f.path}
                      className={`list-item ${f.path === file ? "on" : ""}`}
                      onClick={() => setFile(f.path)}
                      data-testid="dataset-file"
                    >
                      <div style={{ minWidth: 0, flex: 1 }}>
                        <div className="t mono">{f.name}</div>
                        <div className="faint small">
                          {formatBytes(f.size_bytes)}
                        </div>
                      </div>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </Panel>
          {rows.length > 0 && (
            <Panel title={tr.dataset.importBtn(picked.length)}>
              <div className="stack">
                <div>
                  <div className="small muted" style={{ marginBottom: 6 }}>
                    {t.frequencies}
                  </div>
                  <div className="chips">
                    <button
                      className={`chip ${freqs.length === fq.length ? "on" : ""}`}
                      onClick={() =>
                        setFreqs(
                          freqs.length === fq.length ? [] : fq.map((_, i) => i),
                        )
                      }
                    >
                      {t.allFreqs}
                    </button>
                    {fq.map((f, i) => (
                      <button
                        key={i}
                        className={`chip ${freqs.includes(i) ? "on" : ""}`}
                        onClick={() => toggleFreq(i)}
                      >
                        {formatFrequency(f)}
                      </button>
                    ))}
                  </div>
                </div>
                <div>
                  <div className="small muted" style={{ marginBottom: 6 }}>
                    {t.model}
                  </div>
                  <select
                    value={model}
                    onChange={(e) => setModel(e.target.value)}
                    aria-label={t.model}
                    style={{ width: "100%" }}
                  >
                    <option value="">{t.noModel}</option>
                    {(ds.data?.models ?? []).map((m) => (
                      <option key={m.path} value={m.path}>
                        {m.name}
                      </option>
                    ))}
                  </select>
                  {ds.data &&
                    ds.data.model_roots.length > 0 &&
                    ds.data.models.length === 0 && (
                      <div className="small faint" style={{ marginTop: 4 }}>
                        {t.noModels}
                      </div>
                    )}
                </div>
                <div className="row">
                  <button
                    className="btn primary"
                    disabled={!picked.length || !freqs.length || imp.isPending}
                    onClick={run}
                    data-testid="dataset-import"
                  >
                    {t.importBtn(picked.length)}
                  </button>
                  {imp.isPending && (
                    <span className="muted small">{t.importing}</span>
                  )}
                </div>
                {imp.error && (
                  <div className="alert err">
                    {(imp.error as Error).message}
                  </div>
                )}
                {imp.data && (
                  <div
                    className="alert ok"
                    style={{ flexDirection: "column", wordBreak: "break-word" }}
                    data-testid="dataset-result"
                  >
                    <div>
                      {t.done(
                        imp.data.jobs.length,
                        imp.data.jobs.filter((j) => j.created).length,
                      )}
                    </div>
                    {imp.data.jobs.map((j) => (
                      <Link key={j.id} to={`/sonuclar/${j.id}`}>
                        {t.open}: {j.name}
                      </Link>
                    ))}
                  </div>
                )}
              </div>
            </Panel>
          )}
        </div>

        <div className="stack">
          <Panel title={t.designs}>
            {!file && <Empty>{t.pickFile}</Empty>}
            {file && designs.isLoading && <Loading />}
            {designs.error && (
              <div className="alert err">
                {(designs.error as Error).message}
              </div>
            )}
            {designs.data && rows.length === 0 && <Empty>{t.noDesigns}</Empty>}
            {rows.length > 0 && (
              <div className="stack">
                {splits.length > 1 && (
                  <div className="chips">
                    {["all", ...splits].map((s) => (
                      <button
                        key={s}
                        className={`chip ${split === s ? "on" : ""}`}
                        onClick={() => setSplit(s)}
                      >
                        {s === "all" ? tr.common.all : s}
                      </button>
                    ))}
                  </div>
                )}
                <div style={{ overflow: "auto", maxHeight: 640 }}>
                  <table className="table" data-testid="dataset-designs">
                    <thead>
                      <tr>
                        <th>
                          <Check
                            checked={
                              shown.length > 0 &&
                              shown.every((r) => picked.includes(r.id))
                            }
                            onChange={(on) =>
                              setPicked(on ? shown.map((r) => r.id) : [])
                            }
                          >
                            {""}
                          </Check>
                        </th>
                        <th>ID</th>
                        <th>{t.split}</th>
                        <th>{t.unknowns}</th>
                        <th>{t.method}</th>
                        <th>{t.freqs}</th>
                        <th>{t.currents}</th>
                        <th>{t.params}</th>
                        <th>{t.imported}</th>
                      </tr>
                    </thead>
                    <tbody>
                      {shown.map((r) => (
                        <tr
                          key={r.id}
                          onClick={() => toggle(r.id, !picked.includes(r.id))}
                          data-testid="dataset-design"
                        >
                          <td onClick={(e) => e.stopPropagation()}>
                            <Check
                              checked={picked.includes(r.id)}
                              onChange={(on) => toggle(r.id, on)}
                            >
                              {""}
                            </Check>
                          </td>
                          <td className="mono" style={{ fontWeight: 600 }}>
                            {r.id}
                          </td>
                          <td>{r.split}</td>
                          <td className="mono">{formatInt(r.n_unknowns)}</td>
                          <td>{r.solver_method.toUpperCase()}</td>
                          <td className="mono small">
                            {r.frequencies_hz.length} (
                            {formatFrequency(r.frequencies_hz[0])}–
                            {formatFrequency(
                              r.frequencies_hz[r.frequencies_hz.length - 1],
                            )}
                            )
                          </td>
                          <td className="mono">
                            {r.n_current_excitations || "—"}
                          </td>
                          <td
                            className="mono small faint"
                            style={{ maxWidth: 260 }}
                          >
                            {Object.entries(r.params)
                              .map(([k, v]) => `${k}=${v.toPrecision(3)}`)
                              .join(" ")}
                          </td>
                          <td
                            onClick={(e) => e.stopPropagation()}
                            style={{ whiteSpace: "nowrap" }}
                          >
                            {r.imported
                              .slice()
                              .sort(
                                (a, b) =>
                                  (a.freq_index ?? 0) - (b.freq_index ?? 0),
                              )
                              .map((j) => (
                                <Link
                                  key={j.id}
                                  to={`/sonuclar/${j.id}`}
                                  className="small mono"
                                  style={{ marginRight: 6 }}
                                >
                                  {j.freq_index != null
                                    ? formatFrequency(
                                        r.frequencies_hz[j.freq_index],
                                      )
                                    : j.id}
                                  {j.kind === "model" ? " (model)" : ""}
                                </Link>
                              ))}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </Panel>
        </div>
      </div>
    </>
  );
}
