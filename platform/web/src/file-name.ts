const MAX_LENGTH = 100;

/** A file or folder name made from a game's name (no path separators or
 * characters Windows refuses). Pure. */
export function safeFileName(name: string): string {
  const cleaned = name.replace(/[\/\\:*?"<>|\u0000-\u001f]/g, " ").replace(/\s+/g, " ").trim().replace(/\.+$/, "");
  return cleaned.length > 0 ? cleaned.slice(0, MAX_LENGTH) : "Game";
}
