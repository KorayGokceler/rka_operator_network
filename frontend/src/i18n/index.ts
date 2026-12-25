import { tr, type Strings } from './tr';
import { en } from './en';
import { LOCALES, useLang, type Lang } from './lang';
import { translateBackend } from './backend';

export type { Strings } from './tr';
export { LANG_NAMES, LANGS, syncHtmlLang, useLang, type Lang } from './lang';

export const DICTIONARIES: Record<Lang, Strings> = { tr, en };

/** Strings of the current language; the component re-renders when the language changes. */
export function useT(): Strings {
  return DICTIONARIES[useLang((s) => s.lang)];
}

/** Strings of the current language outside components (formatters, API client). Call it at use, never at module level. */
export function getT(): Strings {
  return DICTIONARIES[useLang.getState().lang];
}

export function getLocale(): string {
  return LOCALES[useLang.getState().lang];
}

/**
 * Text written by the backend (always Turkish) in the current language. Call it while rendering, in a component that
 * uses `useT`, so that it follows a language change. Unknown texts are returned unchanged.
 */
export function bt(text: string): string;
export function bt(text: string | null | undefined): string | null | undefined;
export function bt(text: string | null | undefined): string | null | undefined {
  return text && useLang.getState().lang !== 'tr' ? translateBackend(text) : text;
}
