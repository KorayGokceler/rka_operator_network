import { create } from 'zustand';

export type Lang = 'tr' | 'en';
export const LANGS: readonly Lang[] = ['tr', 'en'];
/** Name of each language in that language. */
export const LANG_NAMES: Record<Lang, string> = { tr: 'Türkçe', en: 'English' };
export const LANG_KEY = 'crest.lang';

const isLang = (x: unknown): x is Lang => x === 'tr' || x === 'en';

/** Saved choice, else the browser language (Turkish -> tr, any other -> en), else Turkish. */
export function detectLang(saved: string | null | undefined, browser: string | null | undefined): Lang {
  if (isLang(saved)) return saved;
  if (!browser) return 'tr';
  return /^tr\b/i.test(browser) ? 'tr' : 'en';
}

function savedLang(): string | null {
  try {
    return window.localStorage.getItem(LANG_KEY);
  } catch {
    return null;
  }
}

function browserLang(): string | undefined {
  return typeof navigator === 'undefined' ? undefined : (navigator.languages?.[0] ?? navigator.language);
}

interface LangState {
  lang: Lang;
  setLang: (l: Lang) => void;
}

export const useLang = create<LangState>((set) => ({
  lang: detectLang(savedLang(), browserLang()),
  setLang: (lang) => {
    try {
      window.localStorage.setItem(LANG_KEY, lang);
    } catch {
      /* storage unavailable: the choice lasts for this visit */
    }
    set({ lang });
  },
}));

/** Keeps `<html lang>` equal to the interface language (hyphenation, screen readers, `text-transform`). */
export function syncHtmlLang(): () => void {
  document.documentElement.lang = useLang.getState().lang;
  return useLang.subscribe((s) => {
    document.documentElement.lang = s.lang;
  });
}

/** Locale of `Intl` / `toLocaleString`. */
export const LOCALES: Record<Lang, string> = { tr: 'tr-TR', en: 'en-GB' };
