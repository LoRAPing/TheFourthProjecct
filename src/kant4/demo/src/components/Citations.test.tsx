// @vitest-environment jsdom
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { Citations, formatCitationLabel, uniqueByPage } from "./Citations";
import type { Citation } from "../api/types";

function makeCitation(sourceId: string, fileName: string, page: number | null): Citation {
  return { sourceId, bookId: fileName.replace(".md", ""), fileName, page };
}

describe("uniqueByPage", () => {
  it("쪽수가 없는 같은 문서의 출처를 하나로 합친다", () => {
    const items = uniqueByPage([
      makeCitation("S1", "가나전자_주식소각결정.md", null),
      makeCitation("S2", "가나전자_주식소각결정.md", null),
    ]);
    expect(items).toHaveLength(1);
  });

  it("같은 문서라도 쪽수가 다르면 따로 둔다", () => {
    const items = uniqueByPage([
      makeCitation("S1", "보고서.md", 1),
      makeCitation("S2", "보고서.md", 2),
      makeCitation("S3", "보고서.md", 2),
    ]);
    expect(items.map(formatCitationLabel)).toEqual(["보고서.md 1쪽", "보고서.md 2쪽"]);
  });
});

describe("Citations", () => {
  it("쪽수가 없으면 문서명만 보이고 쪽 글자가 없다", () => {
    render(<Citations citations={[makeCitation("S1", "다라해운_사업보고서.md", null)]} />);
    const item = screen.getByRole("listitem");
    expect(item.textContent).toBe("다라해운_사업보고서.md");
  });
});
