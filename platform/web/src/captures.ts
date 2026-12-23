/**
 * The Capture button (§12): each press downloads one picture of the game.
 *
 * The page asks both workers at once: the GPU worker copies the picture on
 * screen, and the core says what the press means to the running title:
 *   screen   the picture on screen is saved, and the core told so (a title
 *            can ask to hear of it)
 *   game     the title was told and saves its own photo through the album
 *            service, which arrives as "game-photo"; the picture on screen
 *            is saved instead when none comes in time
 *   refused  the title allows no pictures now
 * A title's photo is saved without a press too (its own shutter).
 */
import type { CPUToMainMessage, GPUToMainMessage, MainToCPUMessage, MainToGPUMessage } from "@bindings/protocol";
import { pictureRgba, type RawPicture } from "../bindings/picture.ts";
import { downloadBlob } from "./download.ts";
import { currentGame } from "./game-settings.ts";
import { safeFileName } from "./file-name.ts";

/** How long a title that handles the button gets to save its photo. */
const GAME_PHOTO_WAIT_MS = 3000;
const REPLY_TIMEOUT_MS = 5000;

export const CAPTURE_REFUSED = "This game does not allow pictures right now.";
export const CAPTURE_FAILED = "The picture could not be taken.";

type Answer = "screen" | "game" | "refused";
/** Encodes `picture` and gives it to the player as `fileName`. */
export type PictureSaver = (picture: RawPicture, fileName: string) => Promise<void>;
interface Port<Message> {
  postMessage(message: Message): void;
}

/** Replies matched to requests in order. One that came too late still
 * takes its own place, so it is never mistaken for the next one's. */
class Replies<T> {
  private readonly waiting: ((value: T) => void)[] = [];

  expect(late: T): Promise<T> {
    return new Promise((resolve) => {
      const timer = setTimeout(() => resolve(late), REPLY_TIMEOUT_MS);
      this.waiting.push((value) => {
        clearTimeout(timer);
        resolve(value);
      });
    });
  }

  arrive(value: T): void {
    this.waiting.shift()?.(value);
  }
}

let gpu: Port<MainToGPUMessage> | null = null;
let cpu: Port<MainToCPUMessage> | null = null;
let savePicture: PictureSaver = downloadPng;
let busy = false;
const pictures = new Replies<RawPicture | null>();
const answers = new Replies<Answer>();
const photoWaiters = new Set<() => void>();
const noteListeners = new Set<(text: string) => void>();

export function registerCaptureWorkers(gpuWorker: Port<MainToGPUMessage>, cpuWorker: Port<MainToCPUMessage>,
                                       saver: PictureSaver = downloadPng): void {
  gpu = gpuWorker;
  cpu = cpuWorker;
  savePicture = saver;
}

/** What to tell the player (CaptureNote). */
export function subscribeCaptureNote(fn: (text: string) => void): () => void {
  noteListeners.add(fn);
  return () => noteListeners.delete(fn);
}

function note(text: string): void {
  noteListeners.forEach((fn) => fn(text));
}

const two = (n: number): string => String(n).padStart(2, "0");

/** "Pokemon Scarlet 2026-12-23 14-30-15.png", in the player's time. Pure. */
export function captureFileName(game: string, now: Date): string {
  const date = `${now.getFullYear()}-${two(now.getMonth() + 1)}-${two(now.getDate())}`;
  return `${safeFileName(game)} ${date} ${two(now.getHours())}-${two(now.getMinutes())}-${two(now.getSeconds())}.png`;
}

async function downloadPng(picture: RawPicture, fileName: string): Promise<void> {
  const canvas = new OffscreenCanvas(picture.width, picture.height);
  const context = canvas.getContext("2d");
  if (!context) throw new Error("no 2D canvas");
  context.putImageData(new ImageData(pictureRgba(picture), picture.width, picture.height), 0, 0);
  downloadBlob(await canvas.convertToBlob({ type: "image/png" }), fileName);
}

/** Saves `picture` (null: none could be taken) and says so. */
async function save(picture: RawPicture | null, what: string): Promise<boolean> {
  if (!picture) {
    note(CAPTURE_FAILED);
    return false;
  }
  const fileName = captureFileName(currentGame()?.name ?? "Voland", new Date());
  try {
    await savePicture(picture, fileName);
  } catch {
    note(CAPTURE_FAILED);
    return false;
  }
  note(`${what} saved to your downloads: ${fileName}`);
  return true;
}

function requestPicture(): Promise<RawPicture | null> {
  if (!gpu) return Promise.resolve(null);
  gpu.postMessage({ type: "capture" });
  return pictures.expect(null);
}

/** Saves the picture on screen and tells the core. */
async function saveScreen(picture: Promise<RawPicture | null>): Promise<void> {
  if (await save(await picture, "Picture")) cpu?.postMessage({ type: "capture-saved" });
}

/** Watches for a photo of the title's own from now on; `arrives` is
 * whether one came by GAME_PHOTO_WAIT_MS after it is called. */
function watchForPhoto(): { readonly arrives: () => Promise<boolean>; readonly stop: () => void } {
  let settle: (arrived: boolean) => void = () => undefined;
  const settled = new Promise<boolean>((resolve) => { settle = resolve; });
  const seen = (): void => settle(true);
  let timer: ReturnType<typeof setTimeout> | undefined;
  photoWaiters.add(seen);
  return {
    arrives: () => {
      timer = setTimeout(() => settle(false), GAME_PHOTO_WAIT_MS);
      return settled;
    },
    stop: () => {
      clearTimeout(timer);
      photoWaiters.delete(seen);
    },
  };
}

/** One press of the Capture button. Nothing without a game, or while the
 * last press is still being answered. */
export async function takePicture(): Promise<void> {
  if (busy || !gpu || !cpu || !currentGame()) return;
  busy = true;
  const photo = watchForPhoto(); /* before the core is asked: the title can be quick */
  try {
    const picture = requestPicture();
    cpu.postMessage({ type: "capture-button" });
    const answer = await answers.expect("screen");
    if (answer === "refused") note(CAPTURE_REFUSED);
    else if (answer === "screen") await saveScreen(picture);
    else if (!(await photo.arrives())) {
      cpu.postMessage({ type: "capture-withdraw" }); /* paused before it could: not a second picture later */
      await save(await picture, "Picture");
    }
  } finally {
    photo.stop();
    busy = false;
  }
}

/** The workers' replies; true if `msg` was one. */
export function handleCaptureMessage(msg: CPUToMainMessage | GPUToMainMessage): boolean {
  if (msg.type === "captured") {
    pictures.arrive(msg.picture);
    return true;
  }
  if (msg.type === "capture-answer") {
    answers.arrive(msg.answer);
    return true;
  }
  if (msg.type === "game-photo") {
    photoWaiters.forEach((seen) => seen());
    if (msg.picture) void save(msg.picture, "The game's photo was");
    else void saveScreen(requestPicture()); /* the title asked for the screen */
    return true;
  }
  return false;
}
