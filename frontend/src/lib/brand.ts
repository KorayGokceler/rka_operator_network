/** Names shown in the interface. This is the only place to change them (page title, header, exports). */
export const BRAND = {
  /** company: the wordmark next to the logo */
  company: 'Crest Physics',
  /** product: this application */
  product: 'Crest Studio',
} as const;

/** Browser tab title. */
export const BRAND_TITLE = `${BRAND.product} — ${BRAND.company}`;

/**
 * The wave of the logo: a grey gradient, strongest at the crest (top) and fading towards both ends. The colours are the
 * CSS variables --logo-crest / --logo-foot (styles/global.css); `public/favicon.svg` repeats them.
 */
export const BRAND_WAVE = 'M4 34.9C14.1 34.9 15.9 14.2 24 14.2S33.9 34.9 44 34.9';
