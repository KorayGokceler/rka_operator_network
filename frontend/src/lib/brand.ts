/** Names shown in the interface. This is the only place to change them (page title, header, exports). */
export const BRAND = {
  /** company: the wordmark next to the logo */
  company: 'Crest Physics',
  /** product: this application */
  product: 'Crest Studio',
} as const;

/** Browser tab title. */
export const BRAND_TITLE = `${BRAND.product} — ${BRAND.company}`;

/** The square of the logo keeps its colour; the wave is drawn with `currentColor`. */
export const BRAND_COLORS = { square: '#af4b26' } as const;
