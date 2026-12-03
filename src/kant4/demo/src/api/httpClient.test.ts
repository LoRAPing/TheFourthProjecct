import { afterEach, describe, expect, it, vi } from "vitest";

import { createHttpApiClient } from "./httpClient";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("createHttpApiClient", () => {
  it("질문은 POST /userquery 로 보낸다", async () => {
    const fetchMock = vi.fn(() => Promise.resolve(new Response("{}", { status: 200 })));
    vi.stubGlobal("fetch", fetchMock);
    const client = createHttpApiClient({ baseUrl: "http://api.test", readTimeoutMs: 1000 });

    await client
      .query({ question: "질문", retrievalMode: "hybrid", sessionId: "session-demo0001" })
      .catch(() => undefined);

    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("http://api.test/userquery");
    expect(init.method).toBe("POST");
  });
});
