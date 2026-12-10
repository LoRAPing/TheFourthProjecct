import re
from collections.abc import Sequence
from urllib.parse import unquote, urlsplit

from pydantic import SecretStr

from kant4.util.settings import (
    CacheSettings,
    ModelEndpointSettings,
    SessionSettings,
    Settings,
)

MASK_PLACEHOLDER = "***"
MIN_SECRET_LENGTH = 4
EMAIL_PLACEHOLDER = "[EMAIL]"
EMAIL_PATTERN = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
)

URL_CREDENTIAL_PATTERN = re.compile(r"(://)[^/\s:@]+:[^/\s@]+@")
BEARER_PATTERN = re.compile(r"(?i)\b(Bearer)\s+[^\s\"']+")
CREDENTIAL_NAME_ENDINGS = (
    r"token|secret(?:[_-]?key)?|password|passwd|api[_-]?key|public[_-]?key"
)
ASSIGNMENT_PATTERN = re.compile(
    rf"(?i)(\b[\w-]*(?:{CREDENTIAL_NAME_ENDINGS}))"
    r"([\"']?\s*[=:]\s*[\"']?)"
    r"([^\s,;&\"'}]+)"
)
KNOWN_PREFIX_PATTERN = re.compile(r"\b(?:hf_|sk-|pk-)[A-Za-z0-9_-]{8,}")


def mask_secret_values(text: str) -> str:
    masked_text = URL_CREDENTIAL_PATTERN.sub(rf"\1{MASK_PLACEHOLDER}@", text)
    masked_text = BEARER_PATTERN.sub(rf"\1 {MASK_PLACEHOLDER}", masked_text)
    masked_text = ASSIGNMENT_PATTERN.sub(rf"\1\2{MASK_PLACEHOLDER}", masked_text)
    return KNOWN_PREFIX_PATTERN.sub(MASK_PLACEHOLDER, masked_text)


def mask_email_addresses(text: str) -> str:
    return EMAIL_PATTERN.sub(EMAIL_PLACEHOLDER, text)


def mask_known_secret_values(text: str, secret_values: Sequence[str]) -> str:
    masked_text = text
    for secret_value in sorted(secret_values, key=len, reverse=True):
        if len(secret_value) >= MIN_SECRET_LENGTH:
            masked_text = masked_text.replace(secret_value, MASK_PLACEHOLDER)
    return masked_text


def collect_endpoint_secrets(endpoint: ModelEndpointSettings) -> list[SecretStr]:
    return [] if endpoint.api_token is None else [endpoint.api_token]


def find_url_password(url: str) -> str | None:
    try:
        return urlsplit(url).password
    except ValueError:
        return None


def collect_url_secret_values(url_secret: SecretStr | None) -> list[str]:
    if url_secret is None:
        return []
    url = url_secret.get_secret_value()
    password = find_url_password(url)
    if password is None:
        return [url]
    return list(dict.fromkeys([url, password, unquote(password)]))


def collect_database_secret_values(session: SessionSettings) -> list[str]:
    return collect_url_secret_values(session.database_url)


def collect_redis_secret_values(cache: CacheSettings) -> list[str]:
    return collect_url_secret_values(cache.redis_url)


def collect_secret_values(settings: Settings) -> tuple[str, ...]:
    secrets = [
        *collect_endpoint_secrets(settings.embedding.endpoint),
        *collect_endpoint_secrets(settings.rerank.endpoint),
        *collect_endpoint_secrets(settings.generation.base.endpoint),
        *collect_endpoint_secrets(settings.generation.tuned.endpoint),
        *collect_endpoint_secrets(settings.judge.endpoint),
        *collect_endpoint_secrets(settings.decision.endpoint),
    ]
    for observability_secret in (
        settings.observability.public_key,
        settings.observability.secret_key,
    ):
        if observability_secret is not None:
            secrets.append(observability_secret)
    secret_values = [secret.get_secret_value() for secret in secrets]
    secret_values.extend(collect_database_secret_values(settings.session))
    secret_values.extend(collect_redis_secret_values(settings.cache))
    return tuple(secret_values)
