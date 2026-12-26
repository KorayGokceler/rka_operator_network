import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { bt, useT } from "../i18n";
import {
  useDatasetCatalog,
  useDatasets,
  useImportDataset,
  useRefreshDatasets,
} from "../api/hooks";
import type { CatalogDesign } from "../api/types";
import { Check, Empty, Field, Loading, Toggle } from "../components/ui";
import { Section, Workspace } from "../components/Shell";
import { formatFrequency, formatInt } from "../lib/format";

const MAX_ROWS = 500;

/** Frequencies of a design on the file's nominal grid (jittered designs: index j = j-th band of the grid). */
function gridFreqs(r: CatalogDesign): number[] {
  return r.grid_frequencies_hz && r.grid_frequencies_hz.length === r.frequencies_hz.length
    ? r.grid_frequencies_hz
    : r.frequencies_hz;
}

/** Indices of `hz` (the selected grid frequencies) in a design's frequency list; [] if none match. */
function freqIndices(r: CatalogDesign, hz: number[]): number[] {
  const out: number[] = [];
  gridFreqs(r).forEach((f, i) => {
    if (hz.some((h) => Math.abs(h - f) <= 1e-6 * Math.max(h, f))) out.push(i);
  });
  return out;
}

/**
 * Every design of every shard under the dataset folders (e.g. the whole Google Drive mounted in Colab), found
 * automatically in the background: one table, "Aç" imports a design (if needed) and opens its results.
 */
export default function DatasetPage() {
  const t = useT().dataset;
  const i18n = useT();
  const cat = useDatasetCatalog();
  const ds = useDatasets();
  const refresh = useRefreshDatasets();
  const imp = useImportDataset();
  const navigate = useNavigate();

  const [file, setFile] = useState("");
  const [query, setQuery] = useState("");
  const [split, setSplit] = useState("all");
  const [picked, setPicked] = useState<string[]>([]);
  const [freqHz, setFreqHz] = useState<number[] | null>(null);
  const [model, setModel] = useState("");
  const [opening, setOpening] = useState<string | null>(null);
  const [openErr, setOpenErr] = useState<string | null>(null);

  const all = useMemo(() => cat.data?.designs ?? [], [cat.data]);
  const files = useMemo(
    () =>
      Array.from(new Map(all.map((r) => [r.file, r.file_name])).entries()).sort(
        (a, b) => a[1].localeCompare(b[1]),
      ),
    [all],
  );
  const models = cat.data?.models ?? ds.data?.models ?? [];
  const key = (r: CatalogDesign) => `${r.file}::${r.id}`;

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return all.filter(
      (r) =>
        (!file || r.file === file) &&
        (split === "all" || r.split === split) &&
        (!q ||
          r.id.toLowerCase().includes(q) ||
          r.file_name.toLowerCase().includes(q)),
    );
  }, [all, file, split, query]);
  const shown = filtered.slice(0, MAX_ROWS);
  const splits = useMemo(
    () => Array.from(new Set(all.map((r) => r.split))).sort(),
    [all],
  );
  // frequency chips: union of the frequencies of the filtered designs (shards of different profiles may differ)
  const freqs = useMemo(
    () =>
      Array.from(new Set(filtered.flatMap((r) => gridFreqs(r)))).sort(
        (a, b) => a - b,
      ),
    [filtered],
  );
  // default: the middle frequency (a large design is ~100 MB per frequency)
  useEffect(() => {
    if (freqHz === null && freqs.length)
      setFreqHz([freqs[Math.floor((freqs.length - 1) / 2)]]);
  }, [freqs, freqHz]);
  const sel = freqHz ?? [];

  const idxFor = (r: CatalogDesign) => {
    const i = freqIndices(r, sel);
    return i.length ? i : [Math.floor((r.frequencies_hz.length - 1) / 2)];
  };
  const toggle = (k: string, on: boolean) =>
    setPicked((p) => (on ? [...p, k] : p.filter((x) => x !== k)));
  const toggleFreq = (f: number) =>
    setFreqHz((s) =>
      (s ?? []).includes(f)
        ? (s ?? []).filter((x) => x !== f)
        : [...(s ?? []), f].sort((a, b) => a - b),
    );

  async function openRow(r: CatalogDesign) {
    const fi = idxFor(r)[0];
    const kind = model ? "model" : "data";
    const have = r.imported.find((j) => j.freq_index === fi && j.kind === kind);
    if (have) return navigate(`/sonuclar/${have.id}`);
    setOpening(key(r));
    setOpenErr(null);
    try {
      const res = await imp.mutateAsync({
        file: r.file,
        designs: [r.id],
        freq_indices: [fi],
        model: model || null,
      });
      const job = res.jobs.find((j) => j.kind === kind) ?? res.jobs[0];
      if (job) navigate(`/sonuclar/${job.id}`);
    } catch (e) {
      setOpenErr((e as Error).message);
    } finally {
      setOpening(null);
    }
  }

  // bulk import of the ticked designs, one request per shard file
  async function importPicked() {
    const byFile = new Map<string, CatalogDesign[]>();
    for (const r of all)
      if (picked.includes(key(r)))
        byFile.set(r.file, [...(byFile.get(r.file) ?? []), r]);
    setOpenErr(null);
    for (const [f, rows] of byFile) {
      try {
        await imp.mutateAsync({
          file: f,
          designs: rows.map((r) => r.id),
          freq_indices: idxFor(rows[0]),
          model: model || null,
        });
      } catch (e) {
        setOpenErr((e as Error).message);
        return;
      }
    }
    setPicked([]);
  }

  const st = cat.data;
  const modelName = models.find((m) => m.path === model)?.name;

  const drawer = (
    <>
      <Section id="filter" title={t.filter} value={t.designsCount(filtered.length, all.length)}>
        <div className="fieldset">
          <Field label={t.searchLabel}>
            <input placeholder={t.search} value={query} onChange={(e) => setQuery(e.target.value)} data-testid="dataset-search" />
          </Field>
          {files.length > 1 && (
            <Field label={t.files}>
              <select value={file} onChange={(e) => setFile(e.target.value)} aria-label={t.files}>
                <option value="">
                  {t.allFiles} ({files.length})
                </option>
                {files.map(([p, n]) => (
                  <option key={p} value={p}>
                    {n}
                  </option>
                ))}
              </select>
            </Field>
          )}
          {splits.length > 1 && (
            <Field group label={t.split}>
              <Toggle value={split} onChange={setSplit} options={["all", ...splits].map((s) => ({ value: s, label: s === "all" ? i18n.common.all : s }))} />
            </Field>
          )}
        </div>
      </Section>
      <Section id="freq" title={t.frequencies} value={sel.map((f) => formatFrequency(f)).join(", ") || "—"}>
        <div className="chips">
          {freqs.map((f) => (
            <button key={f} type="button" className={`chip ${sel.includes(f) ? "on" : ""}`} aria-pressed={sel.includes(f)} onClick={() => toggleFreq(f)}>
              {formatFrequency(f)}
            </button>
          ))}
        </div>
      </Section>
      <Section id="model" title={t.model} value={modelName ?? i18n.common.none}>
        <select value={model} onChange={(e) => setModel(e.target.value)} aria-label={t.model} data-testid="dataset-model">
          <option value="">{t.noModel}</option>
          {models.map((m) => (
            <option key={m.path} value={m.path}>
              {m.name}
            </option>
          ))}
        </select>
      </Section>
      <Section id="folders" title={t.folders} value={st ? (st.scanning ? "…" : t.filesCount(st.n_files)) : undefined}>
          {ds.data && (
            <div className="small muted" style={{ marginBottom: 8 }}>
              {t.folders}: {ds.data.roots.length === 0 && t.noFolders}
              {ds.data.roots.map((r) => (
                <span key={r.path} className="mono" style={{ marginRight: 10 }}>
                  {r.path}
                  {!r.exists && (
                    <span className="badge failed" style={{ marginLeft: 4 }}>
                      {t.folderMissing}
                    </span>
                  )}
                </span>
              ))}
            </div>
          )}
          {st && (
            <div
              className="small"
              style={{ marginBottom: 10 }}
              data-testid="dataset-status"
            >
              {st.scanning ? (
                <span className="muted">
                  {t.scanning(st.progress.files, st.progress.opened)}
                </span>
              ) : (
                <span className="muted">
                  {t.scanned(st.n_files, all.length, st.scan_seconds)}
                </span>
              )}
              {st.n_other_h5 > 0 && (
                <span className="faint"> · {t.otherH5(st.n_other_h5)}</span>
              )}
              {st.errors.length > 0 && (
                <div className="faint mono" style={{ wordBreak: "break-all" }}>
                  {t.scanErrors(st.errors.length)}:{" "}
                  {st.errors
                    .slice(0, 3)
                    .map((e) =>
                      typeof e === "string"
                        ? e
                        : `${(e.path ?? "").split("/").pop()}: ${bt(e.error) ?? ""}`,
                    )
                    .join(" · ")}
                </div>
              )}
            </div>
          )}


        <button type="button" className="btn sm" onClick={() => refresh.mutate()} disabled={refresh.isPending || !!st?.scanning} data-testid="dataset-refresh">
          {t.refresh}
        </button>
      </Section>
    </>
  );

  return (
    <Workspace
      title={t.title}
      drawer={drawer}
      scroll
      footer={
        <button
          type="button"
          className="btn primary block"
          disabled={!picked.length || !sel.length || imp.isPending}
          onClick={importPicked}
          data-testid="dataset-import"
        >
          {imp.isPending ? t.importingShort : picked.length ? t.importBtn(picked.length) : t.importNone}
        </button>
      }
    >
      {cat.isLoading && <Loading />}
      {cat.error && <div className="alert err">{bt((cat.error as Error).message)}</div>}
      {openErr && <div className="alert err">{bt(openErr)}</div>}
      {st && all.length === 0 && !st.scanning && <Empty>{t.noFiles}</Empty>}
      {all.length > 0 && (
              <div style={{ overflowX: "auto" }}>
                <table className="table" data-testid="dataset-designs">
                  <thead>
                    <tr>
                      <th>
                        <Check
                          checked={
                            shown.length > 0 &&
                            shown.every((r) => picked.includes(key(r)))
                          }
                          onChange={(on) => setPicked(on ? shown.map(key) : [])}
                        >
                          {""}
                        </Check>
                      </th>
                      <th>ID</th>
                      {files.length > 1 && <th>{t.files}</th>}
                      <th>{t.split}</th>
                      <th>{t.unknowns}</th>
                      <th>{t.freqs}</th>
                      <th>{t.currents}</th>
                      <th>{t.params}</th>
                      <th>{t.imported}</th>
                      <th />
                    </tr>
                  </thead>
                  <tbody>
                    {shown.map((r) => {
                      const k = key(r);
                      return (
                        <tr key={k} data-testid="dataset-design">
                          <td>
                            <Check
                              checked={picked.includes(k)}
                              onChange={(on) => toggle(k, on)}
                            >
                              {""}
                            </Check>
                          </td>
                          <td className="mono" style={{ fontWeight: 600 }}>
                            {r.id}
                          </td>
                          {files.length > 1 && (
                            <td className="muted" style={{ maxWidth: 220, wordBreak: "break-all" }}>
                              {r.file_name}
                            </td>
                          )}
                          <td>{r.split}</td>
                          <td className="mono">{formatInt(r.n_unknowns)}</td>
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
                          <td className="muted cell-cut" title={Object.entries(r.params).map(([p, v]) => `${p} = ${v.toPrecision(3)}`).join("\n")}>
                            {Object.entries(r.params)
                              .map(([p, v]) => `${i18n.demo.paramLabels[p] ?? p} ${v.toPrecision(2)}`)
                              .join(" · ")}
                          </td>
                          <td style={{ whiteSpace: "nowrap" }}>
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
                          <td className="num" style={{ paddingRight: 0 }}>
                            <button
                              className="btn sm"
                              disabled={opening !== null}
                              onClick={() => openRow(r)}
                              data-testid="dataset-open"
                            >
                              {opening === k ? t.opening : t.openBtn}
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
      )}
    </Workspace>
  );
}
