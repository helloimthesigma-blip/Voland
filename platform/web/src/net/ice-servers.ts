/**
 * The player's own STUN / TURN servers for wireless play across the
 * internet (§20: P2P-only by default, Voland names no server). One per
 * line: "stun:host:port", or "turn:host:port username password".
 * Kept in this browser's storage.
 */

const STORAGE_KEY = "voland.wireless.iceServers";

/** Parses the setting's text; lines that are not a stun:/turn(s): URL are skipped. */
export function parseIceServers(text: string): RTCIceServer[] {
  return text.split("\n").map((line) => line.trim().split(/\s+/)).flatMap((parts): RTCIceServer[] => {
    const [url, username, credential] = parts;
    if (!url || !/^(stun|turns?):/.test(url)) return [];
    return [username && credential ? { urls: url, username, credential } : { urls: url }];
  });
}

export function readIceServerText(): string {
  try {
    return globalThis.localStorage?.getItem(STORAGE_KEY) ?? "";
  } catch {
    return "";
  }
}

export function writeIceServerText(text: string): void {
  try {
    globalThis.localStorage?.setItem(STORAGE_KEY, text);
  } catch { /* storage refused: the setting lasts this visit only */ }
}

export function readIceServers(): RTCIceServer[] {
  return parseIceServers(readIceServerText());
}
