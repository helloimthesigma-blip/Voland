/**
 * The console language a browser locale or a stored choice means
 * (src/console-language.ts).
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import { CONSOLE_LANGUAGES, LANGUAGE_AUTO, effectiveLanguage, languageOfLocale } from "../../src/console-language.ts";

test("languageOfLocale: the closest console language", () => {
  const cases: readonly (readonly [string, number])[] = [
    ["en-US", 1], ["en", 1], ["en-GB", 12], ["en-AU", 12], ["ja", 0], ["ja-JP", 0], ["fr-FR", 2], ["fr-CA", 13],
    ["de-AT", 3], ["it", 4], ["es-ES", 5], ["es", 5], ["es-MX", 14], ["es-419", 14], ["nl-BE", 8], ["pt-PT", 9],
    ["pt-BR", 17], ["ru", 10], ["ko-KR", 7], ["zh-CN", 15], ["zh-Hans-CN", 15], ["zh-TW", 16], ["zh-HK", 16],
    ["zh-Hant", 16], ["sv-SE", 1], ["", 1],
  ];
  for (const [locale, language] of cases) assert.equal(languageOfLocale(locale), language, locale);
});

test("effectiveLanguage: Auto (or an unknown value) follows the browser; a choice wins", () => {
  assert.equal(effectiveLanguage(LANGUAGE_AUTO, "ko-KR"), 7);
  assert.equal(effectiveLanguage(6, "ko-KR"), 7); /* legacy zh-CN is not offered */
  assert.equal(effectiveLanguage(0, "en-US"), 0);
  assert.equal(new Set(CONSOLE_LANGUAGES.map((l) => l.value)).size, CONSOLE_LANGUAGES.length);
});
