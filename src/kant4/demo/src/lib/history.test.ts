import { describe, expect, it } from "vitest";

import { HISTORY_STORAGE_KEY } from "./config";
import { loadHistory } from "./history";
import type { KeyValueStorage } from "./storage";

const SESSION_ID = "session-demo0001";

function makeStorage(initial: Record<string, string>): KeyValueStorage {
  const values = new Map(Object.entries(initial));
  return {
    getItem: (key) => values.get(key) ?? null,
    setItem: (key, value) => {
      values.set(key, value);
    },
    removeItem: (key) => {
      values.delete(key);
    },
  };
}

function makeStoredHistory(page: number | null, extraAnswerFields: object = {}): string {
  const citation = {
    sourceId: "S1",
    bookId: "가나전자_주식소각결정",
    fileName: "가나전자_주식소각결정.md",
    page,
  };
  return JSON.stringify({
    version: 1,
    conversations: [
      {
        id: SESSION_ID,
        title: "질문",
        updatedAt: 1,
        messages: [
          { id: "m1", role: "user", text: "질문" },
          {
            id: "m2",
            role: "assistant",
            question: "질문",
            state: "done",
            answer: {
              status: "answered",
              answer: "답",
              citations: [citation],
              ...extraAnswerFields,
            },
          },
        ],
      },
    ],
  });
}

function loadFirstCitationPage(raw: string): number | null | undefined {
  const { conversations } = loadHistory(makeStorage({ [HISTORY_STORAGE_KEY]: raw }));
  const answerMessage = conversations[0]?.messages[1];
  return answerMessage?.role === "assistant" && answerMessage.state === "done"
    ? answerMessage.answer.citations[0]?.page
    : undefined;
}

describe("loadHistory", () => {
  it("쪽수가 null 인 출처가 든 대화를 읽는다", () => {
    expect(loadFirstCitationPage(makeStoredHistory(null))).toBeNull();
  });

  it("쪽수가 숫자인 옛 형식 저장본도 읽는다", () => {
    expect(loadFirstCitationPage(makeStoredHistory(9))).toBe(9);
  });

  it("reason 이 남은 옛 저장본도 읽는다", () => {
    expect(loadFirstCitationPage(makeStoredHistory(2, { reason: "옛 근거" }))).toBe(2);
  });

  it("저장 키는 kant4 접두사를 쓴다", () => {
    expect(HISTORY_STORAGE_KEY.startsWith("kant4:")).toBe(true);
  });

  it("깨진 JSON 저장본은 빈 목록으로 읽는다", () => {
    const { conversations } = loadHistory(makeStorage({ [HISTORY_STORAGE_KEY]: "{깨진" }));
    expect(conversations).toEqual([]);
  });

  it("옛 shipping-rag 접두사 저장본은 읽지 않는다", () => {
    const oldKey = HISTORY_STORAGE_KEY.replace("kant4:", "shipping-rag:");
    const { conversations } = loadHistory(makeStorage({ [oldKey]: makeStoredHistory(null) }));
    expect(conversations).toEqual([]);
  });
});
