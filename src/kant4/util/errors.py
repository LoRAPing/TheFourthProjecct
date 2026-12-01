class SettingsError(Exception):
    def __init__(self, variable_name: str, reason: str) -> None:
        super().__init__(f"환경변수 {variable_name}: {reason}")
        self.variable_name = variable_name
        self.reason = reason
