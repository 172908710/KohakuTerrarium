import { beforeEach, describe, expect, it, vi } from "vitest"

import api, { terrariumAPI } from "./api.js"

beforeEach(() => {
  vi.restoreAllMocks()
})

describe("terrariumAPI.interruptCreature", () => {
  it("posts a plain stop to the unchanged path without a body", async () => {
    const post = vi.spyOn(api, "post").mockResolvedValue({ data: {} })
    await terrariumAPI.interruptCreature("s1", "alice")
    expect(post.mock.calls[0]).toEqual(["/sessions/s1/creatures/alice/interrupt"])
  })

  it("adds send_now=true only for Send now", async () => {
    const post = vi.spyOn(api, "post").mockResolvedValue({ data: {} })
    await terrariumAPI.interruptCreature("s1", "alice", { sendNow: true })
    expect(post.mock.calls[0]).toEqual(["/sessions/s1/creatures/alice/interrupt?send_now=true"])
  })
})
