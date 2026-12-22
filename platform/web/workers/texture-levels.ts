/**
 * How many mip levels the GPU executor gives a texture, and where they
 * come from.
 */

/** Float colour formats: the box filter (gpu-executor.ts buildMips) can
 * read and render them. */
export function buildsMips(format: string): boolean {
  return !format.startsWith("depth") && format !== "stencil8" && !format.endsWith("uint") && !format.endsWith("sint");
}

/** The levels a texture asked for with `asked` gets. `gathered`: its levels
 * arrive by copies from render targets (raster3d.c gpu_gather), so any
 * format has them - a depth pyramid's, an integer one's. */
export function textureLevels(format: string, asked: number, width: number, height: number, gathered: boolean): number {
  if (!gathered && !buildsMips(format)) return 1;
  const full = Math.floor(Math.log2(Math.max(width, height))) + 1;
  return Math.max(1, Math.min(asked, full));
}
