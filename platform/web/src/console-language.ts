/**
 * The console's language (core emulator_set_language): the language
 * games see, and through it the region. "Auto" follows the browser's
 * language. One setting for every game, read when a game starts; stored
 * per browser (storage may be unavailable, which only forgets).
 */

/** SetLanguage values (core set.h), each in its own words. The legacy
 * zh-CN/zh-TW entries (6, 11) are left out for zh-Hans/zh-Hant. */
export const CONSOLE_LANGUAGES: readonly { readonly value: number; readonly code: string; readonly label: string }[] = [
  { value: 1, code: "en-US", label: "English (US)" },
  { value: 12, code: "en-GB", label: "English (UK)" },
  { value: 0, code: "ja", label: "日本語" },
  { value: 2, code: "fr", label: "Français" },
  { value: 13, code: "fr-CA", label: "Français (Canada)" },
  { value: 3, code: "de", label: "Deutsch" },
  { value: 4, code: "it", label: "Italiano" },
  { value: 5, code: "es", label: "Español (España)" },
  { value: 14, code: "es-419", label: "Español (Latinoamérica)" },
  { value: 8, code: "nl", label: "Nederlands" },
  { value: 9, code: "pt", label: "Português" },
  { value: 17, code: "pt-BR", label: "Português (Brasil)" },
  { value: 10, code: "ru", label: "Русский" },
  { value: 7, code: "ko", label: "한국어" },
  { value: 15, code: "zh-Hans", label: "简体中文" },
  { value: 16, code: "zh-Hant", label: "繁體中文" },
];
export const LANGUAGE_AUTO = -1;
const EN_US = 1;
const STORAGE_KEY = "voland.language";

const byValue = (value: number): boolean => CONSOLE_LANGUAGES.some((l) => l.value === value);

/** The console language closest to a browser locale ("fr-BE", "zh-HK",
 * "es-MX"); American English when none is close. Pure. */
export function languageOfLocale(locale: string): number {
  const [base = "", ...rest] = locale.toLowerCase().split(/[-_]/);
  const tags = new Set(rest);
  const pick = (code: string): number => CONSOLE_LANGUAGES.find((l) => l.code === code)?.value ?? EN_US;
  switch (base) {
    case "en": return tags.has("us") || tags.size === 0 || tags.has("ca") || tags.has("ph") ? pick("en-US") : pick("en-GB");
    case "fr": return tags.has("ca") ? pick("fr-CA") : pick("fr");
    case "es": return tags.size === 0 || tags.has("es") ? pick("es") : pick("es-419");
    case "pt": return tags.has("br") ? pick("pt-BR") : pick("pt");
    case "zh": return tags.has("hant") || tags.has("tw") || tags.has("hk") || tags.has("mo") ? pick("zh-Hant") : pick("zh-Hans");
    case "ja": case "de": case "it": case "nl": case "ru": case "ko": return pick(base);
    default: return EN_US;
  }
}

/** The stored choice: a language or LANGUAGE_AUTO (the default). */
export function storedLanguageChoice(): number {
  try {
    const value = Number(globalThis.localStorage?.getItem(STORAGE_KEY) ?? LANGUAGE_AUTO);
    return value === LANGUAGE_AUTO || byValue(value) ? value : LANGUAGE_AUTO;
  } catch {
    return LANGUAGE_AUTO;
  }
}

export function storeLanguageChoice(choice: number): void {
  try {
    globalThis.localStorage?.setItem(STORAGE_KEY, String(choice));
  } catch {
    /* not remembered - still applied */
  }
}

/** The language a choice means for this browser. Pure. */
export function effectiveLanguage(choice: number, locale: string): number {
  return choice === LANGUAGE_AUTO || !byValue(choice) ? languageOfLocale(locale) : choice;
}
