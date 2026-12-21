/**
 * `base` with a run of trailing slashes reduced to one; a base without a
 * trailing slash is returned as it is. A scan from the end rather than
 * `/\/+$/`, whose match is retried from every slash of a long run.
 */
export function withOneTrailingSlash(base: string): string {
  let end = base.length;
  while (end > 0 && base[end - 1] === "/") end -= 1;
  return end === base.length ? base : `${base.slice(0, end)}/`;
}
