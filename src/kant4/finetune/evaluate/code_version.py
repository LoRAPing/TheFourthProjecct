import shutil
import subprocess
from pathlib import Path

GIT_TIMEOUT_SECONDS = 10


def read_git_commit(repo_dir: str | Path) -> str | None:
    git_path = shutil.which("git")
    if git_path is None:
        return None
    try:
        completed = subprocess.run(
            [git_path, "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None
    commit_sha = completed.stdout.strip()
    return commit_sha if completed.returncode == 0 and commit_sha else None
