/**
 * How a texture binding of a draw or dispatch record is filtered and which
 * view its bind group layout names.
 */
import { BIND_CUBE, BIND_CUBE_ARRAY, BIND_FILTERED } from "../bindings/gpu-records.ts";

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
export function hwFiltered(kind: string): boolean { return kind === "F" || kind === "C" || kind === "A"; }
