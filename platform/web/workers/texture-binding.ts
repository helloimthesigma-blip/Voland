/**
 * How a texture binding of a draw or dispatch record is filtered and which
 * view its bind group layout names.
 */
import { BIND_CUBE, BIND_CUBE_ARRAY, BIND_FILTERED, COPY_TO_LINEAR, COPY_TO_SRGB } from "../bindings/gpu-records.ts";

/** How a draw's texture binding is filtered: "" in the shader, else by a
 * hardware sampler - "F" as layers, "C" as a cube map, "A" as an array of
 * cube maps (PipelineSpec.textures). */
export type Filter = "" | "F" | "C" | "A";
export function filterOf(bytes: number): Filter {
  if ((bytes & BIND_FILTERED) === 0) return "";
  return (bytes & BIND_CUBE) === 0 ? "F" : (bytes & BIND_CUBE_ARRAY) === 0 ? "C" : "A";
}
/* A Filter's number in drawPipelineKey (stringCode's are positive). */
export const FILTER_KEYS: Readonly<Record<Exclude<Filter, "">, number>> = { F: -1, C: -2, A: -3 };

/** The layout entry of a texture binding of `kind` (PipelineSpec.textures). */
export function textureLayout(kind: string): GPUTextureBindingLayout {
  return hwFiltered(kind)
    ? { sampleType: "float", viewDimension: kind === "C" ? "cube" : kind === "A" ? "cube-array" : "2d-array" }
    : { sampleType: kind as GPUTextureSampleType, viewDimension: "2d-array" };
}
/** The 8-bit format that differs from `format` in its sRGB conversion only
 * (BIND_OTHER_GAMMA); null: it has none. */
export function siblingFormat(format: GPUTextureFormat): GPUTextureFormat | null {
  switch (format) {
    case "rgba8unorm": return "rgba8unorm-srgb";
    case "rgba8unorm-srgb": return "rgba8unorm";
    case "bgra8unorm": return "bgra8unorm-srgb";
    case "bgra8unorm-srgb": return "bgra8unorm";
    default: return null;
  }
}
/** How often a blit's shader applies the sRGB curve to what it samples
 * (above 0: encodes, below: decodes), so that the destination's bytes are
 * the source's, or the source's converted as a COPY record says: sampling an
 * sRGB texture decodes once, and writing to one encodes once. */
export function gammaSteps(srcSrgb: boolean, dstSrgb: boolean, convert: number): number {
  const wanted = convert === COPY_TO_SRGB ? 1 : convert === COPY_TO_LINEAR ? -1 : 0;
  return wanted + (srcSrgb ? 1 : 0) - (dstSrgb ? 1 : 0);
}
export function hwFiltered(kind: string): boolean { return kind === "F" || kind === "C" || kind === "A"; }
