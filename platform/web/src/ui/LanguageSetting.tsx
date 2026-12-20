/**
 * The console's language (src/console-language.ts): the language games
 * use, for every game. Auto follows the browser's language. A game reads
 * it as it starts, so a change applies from the next start.
 */
import { For, createSignal } from "solid-js";
import { CONSOLE_LANGUAGES, LANGUAGE_AUTO, effectiveLanguage, languageOfLocale, storeLanguageChoice, storedLanguageChoice } from "../console-language";

interface LanguageSettingProps {
  readonly setLanguage: (language: number) => void;
}

function LanguageSetting(props: LanguageSettingProps) {
  const [choice, setChoice] = createSignal(storedLanguageChoice());
  const browser = CONSOLE_LANGUAGES.find((l) => l.value === languageOfLocale(navigator.language))?.label ?? "English (US)";
  const choose = (value: number): void => {
    setChoice(value);
    storeLanguageChoice(value);
    props.setLanguage(effectiveLanguage(value, navigator.language));
  };
  return (
    <label class="voland-setting" data-testid="console-language">
      <span>Console language</span>
      <select value={String(choice())} onChange={(e) => choose(Number(e.currentTarget.value))}>
        <option value={String(LANGUAGE_AUTO)}>{`Auto - ${browser}`}</option>
        <For each={CONSOLE_LANGUAGES}>{(l) => <option value={String(l.value)}>{l.label}</option>}</For>
      </select>
      <small>The language games show, if they have it (else English). For every game; applies when a game starts.</small>
    </label>
  );
}

export default LanguageSetting;
