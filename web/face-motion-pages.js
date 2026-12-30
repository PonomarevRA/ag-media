/** Reject invalid handles before using a manifest for either POST or direct download. */
export function isFaceMotionManifest(report) {
  return report?.schema === "face-motion/paged-v1" && ["ok", "no-faces"].includes(report.status)
    && typeof report.handle === "string" && /^[a-f0-9]{32}$/i.test(report.handle)
    && Number.isInteger(report.frameCount) && report.frameCount > 0
    && Number.isInteger(report.startMs) && report.startMs >= 0
    && Number.isInteger(report.endMs) && report.endMs > report.startMs;
}

/** A page covers a half-open interval, including intervals where no face could be measured. */
function covers(page, timeMs) {
  return page && page.startMs <= timeMs && timeMs < page.endMs;
}

/** Keep the displayed page, one lookahead and at most one explicit short override. */
export function createFaceMotionPages(manifest, request, refresh, failed, interval = null) {
  let current, next, pending, prefetchedAt;
  let blocked = false;

  /** Stop an obsolete read on seek, source replacement or either visibility switch. */
  function cancel() {
    pending?.abort();
    pending = undefined;
    prefetchedAt = undefined;
    blocked = false;
  }

  /** Avoid a new request per rendered frame while the current read is in flight or needs a retry. */
  async function load(timeMs, ahead) {
    const controller = new AbortController();
    pending = controller;
    let page;
    try {
      page = await request("face-motion-page", {handle: manifest.handle, timeMs}, {signal: controller.signal});
      if (controller.signal.aborted) return;
      if (page?.schema !== "face-motion/v1" || !["ok", "no-faces"].includes(page.status)
          || !Array.isArray(page.frames) || !covers(page, timeMs)
          || !Number.isInteger(page.startMs) || !Number.isInteger(page.endMs)
          || page.startMs < manifest.startMs || page.endMs > manifest.endMs) {
        throw new Error("Invalid contour page");
      }
    } catch {
      if (controller.signal.aborted) return;
      pending = undefined;
      // A failed speculative read can be retried once when the playhead actually arrives.
      if (ahead) return;
      blocked = true;
      failed();
      return;
    }
    pending = undefined;
    if (ahead) next = page;
    else current = page;
    refresh();
  }

  /** Read synchronously during painting, and initiate only the missing live request. */
  function pageAt(timeMs, live) {
    // Outside a successful spot check resume the full track, never stretch the last face.
    if (covers(interval, timeMs)) return interval;
    if (!Number.isFinite(timeMs) || !covers(manifest, timeMs)) return;
    if (!live) {
      if (covers(current, timeMs)) return current;
      if (covers(next, timeMs)) return next;
      return;
    }
    if (covers(next, timeMs)) {
      current = next;
      next = undefined;
    }
    if (!covers(current, timeMs)) {
      if (!pending && !blocked) {
        current = next = undefined;
        load(Math.floor(timeMs), false);
      }
      return;
    }
    if (!pending && !next && current.endMs < manifest.endMs && prefetchedAt !== current.endMs) {
      prefetchedAt = current.endMs;
      load(current.endMs, true);
    }
    return current;
  }

  return {cancel, pageAt};
}
