import type { Citation } from "../api/types";

/** 출처 한 줄 (같은 문서 · 쪽은 한 번만. 쪽수가 없으면 문서명만) */
export interface CitationItem {
  key: string;
  fileName: string;
  page: number | null;
}

interface CitationsProps {
  citations: Citation[];
}

/** 같은 문서 · 쪽의 출처를 하나로 합친다. 쪽수가 없는 출처는 문서명으로만 합친다 */
export function uniqueByPage(citations: Citation[]): CitationItem[] {
  const seen = new Map<string, CitationItem>();
  for (const { fileName, page } of citations) {
    const key = page === null ? fileName : `${fileName}#${page}`;
    if (!seen.has(key)) {
      seen.set(key, { key, fileName, page });
    }
  }
  return [...seen.values()];
}

/** 출처 한 줄의 글자: 쪽수가 있으면 "문서명 9쪽", 없으면 "문서명" */
export function formatCitationLabel({ fileName, page }: CitationItem): string {
  return page === null ? fileName : `${fileName} ${page}쪽`;
}

/** 출처 목록: "가나전자_주식소각결정.md" 꼴(쪽수가 있으면 "… 9쪽"). source_id 는 요청 안에서만 유효해 보여 주지 않는다 */
export function Citations({ citations }: CitationsProps) {
  const items = uniqueByPage(citations);
  if (items.length === 0) {
    return <p className="text-zinc-500">출처 없음</p>;
  }
  return (
    <ul className="flex flex-wrap gap-1.5">
      {items.map((item) => (
        <li
          key={item.key}
          className="rounded-md border border-zinc-200 px-2 py-0.5 text-xs text-zinc-700 dark:border-zinc-700 dark:text-zinc-300"
        >
          {formatCitationLabel(item)}
        </li>
      ))}
    </ul>
  );
}
