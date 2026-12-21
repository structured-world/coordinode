/**
 * Locale-independent string order for reports, evidence and SBOMs: the same
 * input gives the same bytes on every runner, which `localeCompare` does not
 * promise.
 */
export function byCodeUnit(a: string, b: string): number {
  if (a < b) return -1;
  return a > b ? 1 : 0;
}
