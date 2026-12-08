class EvaluationError(Exception):
    pass


class EvaluationDatasetError(EvaluationError):
    pass


class EvaluationSetupError(EvaluationError):
    pass


class FinalTestSplitGuardError(EvaluationError):
    pass


class JudgeCallFailedError(EvaluationError):
    pass


class RagasMetricCallError(EvaluationError):
    pass


class RunComparisonMismatchError(EvaluationError):
    pass


class RunFileReadError(EvaluationError):
    pass


class OutputDirectoryExistsError(EvaluationError):
    pass
