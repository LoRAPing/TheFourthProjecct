from collections.abc import Generator
from contextlib import contextmanager

from kant4.shared_model.errors import ModelCallError, ModelTimeoutError


@contextmanager
def translate_transport_errors(role_label: str) -> Generator[None]:
    try:
        yield
    except TimeoutError as error:
        raise ModelTimeoutError(
            f"{role_label} 모델 호출 시간이 초과되었다. "
            "모델 서버 상태와 타임아웃 설정을 확인한다"
        ) from error
    except OSError as error:
        raise ModelCallError(
            f"{role_label} 모델 서버에 연결하지 못했다. 서버 주소와 네트워크를 확인한다"
        ) from error
