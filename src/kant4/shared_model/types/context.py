from pydantic import Field

from kant4.shared_model.types.base import ContractModel


class RequestContext(ContractModel):
    request_id: str = Field(min_length=1)
    trace_id: str | None = None
