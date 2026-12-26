// An out-of-memory error is reported by one failed call, not by every later one. Needs dist/, no GPU.
import assert from "node:assert/strict";
import test from "node:test";

import { MelatoninContext } from "../dist/index.js";

test("a reported out-of-memory error does not relabel a later failure", async () => {
  let pending = "buffer allocation failed";
  const context = new MelatoninContext({
    adapter_name: () => "fake",
    wait_device_lost: () => new Promise(() => {}),
    is_device_lost: () => false,
    last_oom_error: () => pending,
    take_last_oom_error: () => {
      const message = pending;
      pending = undefined;
      return message;
    },
    run_custom_wgsl: async () => {
      throw Object.assign(new Error("shape mismatch"), { code: "GPU_ERROR" });
    },
  });
  const run = () => context.runCustomWgsl("", [0], { shape: [1, 1] });

  await assert.rejects(run(), { code: "OUT_OF_MEMORY" });
  assert.equal(context.lastOomError, null);
  await assert.rejects(run(), { code: "GPU_ERROR" });
});
