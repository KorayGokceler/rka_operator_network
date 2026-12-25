import { BRAND, BRAND_COLORS } from '../lib/brand';

/**
 * The Crest Physics mark: a wave crest under a square. The stroke takes the text colour, the square stays orange.
 * Geometry on a 48 x 40 grid; `public/favicon.svg` draws the same shapes.
 */
export function CrestMark({ height = 24, className }: { height?: number; className?: string }) {
  return (
    <svg className={className} width={height * 1.2} height={height} viewBox="0 0 48 40" aria-hidden="true" focusable="false">
      <rect x="20.9" y="2" width="6.2" height="6.2" fill={BRAND_COLORS.square} />
      <path d="M4 34.9C14.1 34.9 15.9 14.2 24 14.2S33.9 34.9 44 34.9" fill="none" stroke="currentColor" strokeWidth="6" />
    </svg>
  );
}

/** Mark + company name. `size` is the font size of the name in px; the proportions are those of the logo. */
export function BrandLogo({ size = 18, product = false }: { size?: number; product?: boolean }) {
  return (
    <span className="brand-logo" style={{ fontSize: size }} data-testid="brand-logo">
      <CrestMark height={size * 1.341} />
      <span className="brand-name">{BRAND.company}</span>
      {product && <span className="brand-product">{BRAND.product}</span>}
    </span>
  );
}
