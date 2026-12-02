import { create } from 'zustand';

export type Theme = 'dark' | 'light';
export type ToastKind = 'info' | 'error' | 'success';

export interface Toast {
  id: number;
  kind: ToastKind;
  message: string;
}

function safeGet(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}
function safeSet(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    /* ignore */
  }
}

function initialTheme(): Theme {
  const saved = safeGet('rka.theme');
  if (saved === 'dark' || saved === 'light') return saved;
  return 'dark';
}

interface UiState {
  theme: Theme;
  toasts: Toast[];
  setTheme: (t: Theme) => void;
  toggleTheme: () => void;
  pushToast: (kind: ToastKind, message: string, ttlMs?: number) => void;
  dismissToast: (id: number) => void;
}

let toastSeq = 1;

export const useUi = create<UiState>((set, get) => ({
  theme: initialTheme(),
  toasts: [],
  setTheme: (theme) => {
    safeSet('rka.theme', theme);
    set({ theme });
  },
  toggleTheme: () => get().setTheme(get().theme === 'dark' ? 'light' : 'dark'),
  pushToast: (kind, message, ttlMs = 6000) => {
    // de-duplicate identical visible messages
    if (get().toasts.some((t) => t.message === message && t.kind === kind)) return;
    const id = toastSeq++;
    set((s) => ({ toasts: [...s.toasts, { id, kind, message }].slice(-5) }));
    if (ttlMs > 0) setTimeout(() => get().dismissToast(id), ttlMs);
  },
  dismissToast: (id) => set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })),
}));

export function toastError(e: unknown): void {
  const msg = e instanceof Error ? e.message : String(e);
  useUi.getState().pushToast('error', msg);
}

/* ------------------------------------------------------------ persisted prefs */

interface PrefsState {
  geometryId: string | null;
  frequencyHz: number;
  /** frequency each geometry was generated for / last analysed at (client-side fallback for geometries that carry no mesh_frequency_hz) */
  geometryFreqs: Record<string, number>;
  setGeometryId: (id: string | null) => void;
  setFrequencyHz: (f: number) => void;
  setGeometryFreq: (id: string, hz: number) => void;
}

function loadFreqMap(): Record<string, number> {
  try {
    const o = JSON.parse(safeGet('rka.geometryFreqs') ?? '{}') as unknown;
    if (!o || typeof o !== 'object') return {};
    return Object.fromEntries(Object.entries(o).filter(([, v]) => typeof v === 'number' && v > 0));
  } catch {
    return {};
  }
}

function loadNumber(key: string, d: number): number {
  const v = Number(safeGet(key));
  return Number.isFinite(v) && v > 0 ? v : d;
}

export const usePrefs = create<PrefsState>((set, get) => ({
  geometryId: safeGet('rka.geometryId'),
  frequencyHz: loadNumber('rka.frequencyHz', 3e8),
  geometryFreqs: loadFreqMap(),
  setGeometryId: (geometryId) => {
    safeSet('rka.geometryId', geometryId ?? '');
    set({ geometryId });
  },
  setFrequencyHz: (frequencyHz) => {
    safeSet('rka.frequencyHz', String(frequencyHz));
    set({ frequencyHz });
  },
  setGeometryFreq: (id, hz) => {
    if (!(hz > 0)) return;
    const geometryFreqs = { ...get().geometryFreqs, [id]: hz };
    safeSet('rka.geometryFreqs', JSON.stringify(geometryFreqs));
    safeSet('rka.frequencyHz', String(hz));
    set({ geometryFreqs, frequencyHz: hz });
  },
}));

/**
 * Frequency to use for a geometry: the one the backend recorded at generation (geometry.mesh_frequency_hz),
 * else the client-side remembered one, else the last global one.
 */
export function geometryFrequency(
  s: Pick<PrefsState, 'geometryFreqs' | 'frequencyHz'>,
  id: string | null | undefined,
  geometry?: { mesh_frequency_hz?: number | null } | null,
): number {
  const stored = geometry?.mesh_frequency_hz;
  if (typeof stored === 'number' && stored > 0) return stored;
  return (id ? s.geometryFreqs[id] : undefined) ?? s.frequencyHz;
}
