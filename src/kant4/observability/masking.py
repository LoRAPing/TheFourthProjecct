import re
from collections.abc import Sequence

from kant4.util import mask_secret_values
from kant4.util.secret_masking import mask_known_secret_values

EMAIL_PLACEHOLDER = "[EMAIL]"
EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


class TraceTextMasker:
    def __init__(self, secret_values: Sequence[str]) -> None:
        self._secret_values = tuple(secret_values)

    def mask_text(self, text: str) -> str:
        known_secrets_masked = mask_known_secret_values(text, self._secret_values)
        patterns_masked = mask_secret_values(known_secrets_masked)
        return EMAIL_PATTERN.sub(EMAIL_PLACEHOLDER, patterns_masked)
