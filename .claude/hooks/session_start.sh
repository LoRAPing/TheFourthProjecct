#!/usr/bin/env bash
# 세션이 시작될 때 프로젝트 상태를 출력한다. 출력은 Claude 의 맥락에 들어간다.
# 비밀 값(.env 등)은 읽지 않는다. 실패해도 세션을 막지 않도록 항상 exit 0.

cd "${CLAUDE_PROJECT_DIR:-.}" 2>/dev/null || exit 0

echo "## 프로젝트 상태 (session_start.sh)"

branch=$(git branch --show-current 2>/dev/null)
echo "- 브랜치: ${branch:-알 수 없음}"

echo "- 최근 커밋:"
git log --oneline -5 2>/dev/null | sed 's/^/    /'

changes=$(git status --short 2>/dev/null | head -20)
if [ -n "$changes" ]; then
  echo "- 바뀐 파일 (최대 20개):"
  echo "$changes" | sed 's/^/    /'
else
  echo "- 바뀐 파일: 없음"
fi

if [ -d _workspace ]; then
  recent=$(ls -1t _workspace 2>/dev/null | head -3)
  if [ -n "$recent" ]; then
    echo "- 최근 작업 폴더 (_workspace):"
    echo "$recent" | sed 's/^/    /'
  fi
fi

for skill in project-structure coding-guide; do
  if [ -f ".claude/skills/$skill/SKILL.md" ]; then
    echo "- 스킬 확인: $skill (code-writer · code-reviewer 에 미리 로드)"
  else
    echo "- [경고] 스킬 없음: .claude/skills/$skill/SKILL.md — 코드를 쓰기 전에 사용자에게 알린다"
  fi
done

exit 0
