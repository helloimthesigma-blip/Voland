/**
 * "Compatibility report": when a game misbehaves, one click collects what
 * is needed to see why (src/compat-report.ts) - copy it or save it as a
 * file to share.
 */
import { Show, createSignal } from "solid-js";
import { formatReport, requestCoreReport } from "../compat-report";
import { downloadBlob } from "../download";
import { getGuestConsole } from "../guest-console";
import { titleNames } from "../saves";

interface CompatReportProps {
  readonly titleId: string;
  readonly fileName: string;
  readonly gpuAdapter: string;
}

/** The report's text for the running game (also the crash panel's). */
export async function buildReportText(props: CompatReportProps): Promise<string> {
  const guest = getGuestConsole();
  const core = await requestCoreReport();
  return formatReport(core, {
    gameName: titleNames()[props.titleId] ?? props.fileName,
    runState: guest.runState,
    runDetail: [guest.detail, guest.advice].filter((part) => part !== "").join(". "),
    fps: guest.fps,
    gpuAdapter: props.gpuAdapter,
    userAgent: navigator.userAgent,
    settings: location.search.replace(/^\?/, ""),
    now: new Date(),
  });
}

function CompatReport(props: CompatReportProps) {
  const [text, setText] = createSignal<string | null>(null);
  const [copied, setCopied] = createSignal(false);

  async function build(): Promise<void> {
    setText(await buildReportText(props));
    setCopied(false);
  }

  function download(): void {
    const body = text();
    if (!body) return;
    downloadBlob(new Blob([body], { type: "text/plain" }), `voland-report-${props.titleId}.txt`);
  }

  return (
    <div class="voland-report" data-testid="compat">
      <div class="voland-player-bar">
        <button type="button" data-testid="compat-build" onClick={() => void build()}>
          {text() ? "Refresh report" : "Compatibility report"}
        </button>
        <Show when={text()}>
          <button type="button" data-testid="compat-copy"
            onClick={() => void navigator.clipboard?.writeText(text() ?? "").then(() => setCopied(true))}>
            {copied() ? "Copied" : "Copy"}
          </button>
          <button type="button" onClick={download}>Save as file</button>
        </Show>
      </div>
      <Show when={text()}>
        {(body) => <pre class="voland-report-text" data-testid="compat-text">{body()}</pre>}
      </Show>
    </div>
  );
}

export default CompatReport;
