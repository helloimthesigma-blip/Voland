/* e2e's global setup: on macOS no test browser starts unless the GPU
 * sentinel runs and has not tripped (tools/run-guard.mjs). */
import { requireSentinel } from "../tools/run-guard.mjs";

export default function globalSetup() {
  requireSentinel("npm run e2e");
}
