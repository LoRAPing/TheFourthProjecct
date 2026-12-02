interface TeamLogoProps {
  /** 서버가 정상이 아닐 때 표시 점을 경고 색으로 바꾼다 */
  isSinking?: boolean;
}

/** 프로젝트 글자 로고 "KANT 4 RAG". 서버가 정상이 아니면 점이 경고 색이 된다 */
export function TeamLogo({ isSinking = false }: TeamLogoProps) {
  return (
    <div className="flex items-center gap-2">
      <span
        aria-hidden="true"
        className={`size-2.5 rounded-full ${isSinking ? "bg-amber-500" : "bg-[#2450c2] dark:bg-[#9db8ff]"}`}
      />
      <span className="text-sm font-bold tracking-wide text-zinc-900 dark:text-zinc-100">
        KANT 4 RAG
      </span>
    </div>
  );
}
