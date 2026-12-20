/**
 * The nickname a tapped figure is registered under (nfp RegisterInfo):
 * its dump's file name without the extension, at most ten characters
 * (code points, never a split surrogate pair), "amiibo" when nothing is
 * left. Pure.
 */
export const AMIIBO_NICKNAME_CHARS = 10;

export function amiiboNickname(fileName: string): string {
  const dot = fileName.lastIndexOf(".");
  const stem = (dot >= 0 ? fileName.slice(0, dot) : fileName).trim();
  const chars = Array.from(stem).slice(0, AMIIBO_NICKNAME_CHARS).join("");
  return chars.length > 0 ? chars : "amiibo";
}
