from kant4.observability import TraceTextMasker
from kant4.util.secret_masking import MASK_PLACEHOLDER

CREDENTIAL_VALUE = "lf-secret-value-1234"
SHORT_CREDENTIAL = "abc"


def test_mask_text_replaces_known_secret_values() -> None:
    masker = TraceTextMasker([CREDENTIAL_VALUE])
    masked_text = masker.mask_text(f"키는 {CREDENTIAL_VALUE} 입니다")
    assert CREDENTIAL_VALUE not in masked_text
    assert MASK_PLACEHOLDER in masked_text


def test_mask_text_replaces_email_addresses() -> None:
    masked_text = TraceTextMasker([]).mask_text(
        "연락처는 user.name+tag@example.co.kr 입니다"
    )
    assert masked_text == "연락처는 [EMAIL] 입니다"


def test_mask_text_applies_util_secret_patterns() -> None:
    masked_text = TraceTextMasker([]).mask_text("Authorization: Bearer abc.def-123")
    assert "abc.def-123" not in masked_text


def test_mask_text_keeps_text_without_sensitive_values() -> None:
    plain_text = "배송 지연 보상은 어떻게 받나요?"
    assert TraceTextMasker([CREDENTIAL_VALUE]).mask_text(plain_text) == plain_text


def test_mask_text_ignores_known_values_that_are_too_short() -> None:
    plain_text = "abc 는 흔한 문자열이다"
    assert TraceTextMasker([SHORT_CREDENTIAL]).mask_text(plain_text) == plain_text


def test_mask_text_masks_secret_that_sits_next_to_an_email() -> None:
    masked_text = TraceTextMasker([CREDENTIAL_VALUE]).mask_text(
        f"a@b.com {CREDENTIAL_VALUE}"
    )
    assert masked_text == f"[EMAIL] {MASK_PLACEHOLDER}"
