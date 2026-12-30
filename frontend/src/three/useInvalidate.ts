import { useEffect } from 'react';
import { useThree } from '@react-three/fiber';

/** Requests a new frame whenever any dependency changes (frameloop="demand"). */
export function useInvalidate(deps: unknown[]): void {
  const invalidate = useThree((s) => s.invalidate);
  useEffect(() => {
    invalidate();
    // a second frame lets freshly uploaded buffers settle
    const t = setTimeout(invalidate, 60);
    return () => clearTimeout(t);
  }, deps); // eslint-disable-line react-hooks/exhaustive-deps -- the caller names the dependencies
}
