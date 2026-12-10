from kant4.util import SettingsError


def test_settings_error_carries_variable_name_and_reason() -> None:
    error = SettingsError("API_PORT", "정수여야 한다")
    assert error.variable_name == "API_PORT"
    assert error.reason == "정수여야 한다"


def test_settings_error_message_names_variable_and_reason() -> None:
    message = str(SettingsError("API_PORT", "정수여야 한다"))
    assert "API_PORT" in message
    assert "정수여야 한다" in message
