import type { Theme } from '../store/ui';

/** Colours of the 3-D scenes. `bg` equals --bg of the theme: the scene and the page share one ground. */
export const SCENE: Record<Theme, { bg: string; body: string; line: string; soft: string; accent: string; ink: string }> = {
  light: { bg: '#f3f4f4', body: '#c4c9cc', line: '#33393e', soft: '#a3a9ae', accent: '#0b6b60', ink: '#16191c' },
  dark: { bg: '#131517', body: '#8d9499', line: '#0b0d0e', soft: '#5f676d', accent: '#4fb8a8', ink: '#e8e9ea' },
};
