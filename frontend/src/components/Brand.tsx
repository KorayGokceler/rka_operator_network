import { useId } from 'react';
import { BRAND, BRAND_WAVE } from '../lib/brand';

/** The Crest Physics mark: a wave crest in a grey gradient. */
export function CrestMark({ height = 18, className }: { height?: number; className?: string }) {
  const id = `crest-${useId().replace(/:/g, '')}`;
  return (
    <svg className={className} width={(height * 42) / 28} height={height} viewBox="3 10.6 42 28" aria-hidden="true" focusable="false">
      <defs>
        <linearGradient id={id} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="var(--logo-crest)" />
          <stop offset="1" stopColor="var(--logo-foot)" />
        </linearGradient>
      </defs>
      <path d={BRAND_WAVE} fill="none" stroke={`url(#${id})`} strokeWidth="6" />
    </svg>
  );
}

/** Mark + company name. `size` is the font size of the name in px. */
export function BrandLogo({ size = 16 }: { size?: number }) {
  return (
    <span className="brand-logo" style={{ fontSize: size }} data-testid="brand-logo">
      <CrestMark height={size * 1.1} />
      <span className="brand-name">{BRAND.company}</span>
    </span>
  );
}
