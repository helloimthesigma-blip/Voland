/**
 * platform/web/src/ui/AmiiboPanel.tsx
 *
 * amiibo: the player's own figure, as a tag dump file (an NTAG215 image,
 * usually a .bin of 540 bytes), goes on a virtual NFC reader - like
 * holding the figure to the controller when the game asks. The core reads
 * only the tag's plain UID and figure id and decrypts nothing
 * (core/hle/services/nfp/nfp.h); what a game stores on the figure is kept
 * for this session. Voland ships no amiibo data.
 */
import { Show, createSignal } from "solid-js";

/** The virtual amiibo reader (protocol.ts amiibo-tap / amiibo-remove). */
export interface AmiiboReader {
  readonly tap: (name: string, dump: ArrayBuffer) => void;
  readonly remove: () => void;
}

interface AmiiboPanelProps {
  readonly reader: AmiiboReader;
}

/* A tag dump holds the figure id at 0x54..0x5b. */
const MIN_DUMP_BYTES = 0x5c;
const MAX_DUMP_BYTES = 4096;

function AmiiboPanel(props: AmiiboPanelProps) {
  const [onReader, setOnReader] = createSignal<string | null>(null);
  const [note, setNote] = createSignal("");

  async function tap(file: File): Promise<void> {
    if (file.size < MIN_DUMP_BYTES || file.size > MAX_DUMP_BYTES) {
      setNote(`${file.name} is not an amiibo tag dump (${file.size} bytes).`);
      return;
    }
    props.reader.tap(file.name, await file.arrayBuffer());
    setOnReader(file.name);
    setNote("");
  }

  return (
    <div class="voland-amiibo" data-testid="amiibo-panel">
      <h3>amiibo</h3>
      <p class="voland-load-note">
        When a game asks you to touch an amiibo, choose the figure's dump file (.bin).
        It stays on the reader until you take it off.
      </p>
      <div class="voland-setting">
        <label class="voland-load-button">
          Put an amiibo on the reader…
          <input type="file" hidden accept=".bin,.nfc,.ntag" data-testid="amiibo-file"
                 onChange={(e) => {
                   const file = e.currentTarget.files?.[0];
                   e.currentTarget.value = "";
                   if (file) void tap(file);
                 }} />
        </label>
        <Show when={onReader()}>
          <button type="button" class="voland-load-button voland-load-secondary" data-testid="amiibo-remove"
                  onClick={() => { props.reader.remove(); setOnReader(null); }}>
            Take it off
          </button>
        </Show>
      </div>
      <Show when={onReader()}>{(name) => <p class="voland-load-note" data-testid="amiibo-on">On the reader: {name()}</p>}</Show>
      <Show when={note()}>{(text) => <p class="voland-load-note">{text()}</p>}</Show>
    </div>
  );
}

export default AmiiboPanel;
