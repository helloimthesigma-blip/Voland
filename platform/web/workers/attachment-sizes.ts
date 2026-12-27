/**
 * How a draw whose depth buffer is not its colour targets' size is drawn
 * (gpu-executor.ts draw()). The console allows it and draws over their
 * overlap; WebGPU wants every attachment of a pass the same size. Apart
 * from the executor so the rule can be tested.
 */

export interface Size { readonly width: number; readonly height: number }

/** - "direct": the sizes agree.
 * - "depth-proxy": the draw tests against a copy of the depth buffer of
 *   the colour targets' size (no stencil: a draw cannot copy that).
 * - "colour-proxy": the colour targets are drawn through copies of the
 *   depth buffer's size.
 * - "no-depth": neither can be done here; the draw goes without depth. */
export type AttachmentPlan = "direct" | "depth-proxy" | "colour-proxy" | "no-depth";

/** The plan for these sizes. `stencil`: the draw tests stencil;
 * `singleLayer`: every colour target has one layer; `wideViewports`: the
 * device takes a viewport larger than the pass's attachments, which a
 * colour proxy smaller than its target needs (clip space spans the
 * target, whatever the proxy holds of it). Pure. */
export function attachmentPlan(color: Size, depth: Size, stencil: boolean, singleLayer: boolean, wideViewports: boolean): AttachmentPlan {
  if (color.width === depth.width && color.height === depth.height) return "direct";
  if (!stencil) return "depth-proxy";
  if (!singleLayer) return "no-depth";
  const covers = depth.width >= color.width && depth.height >= color.height;
  return covers || wideViewports ? "colour-proxy" : "no-depth";
}
