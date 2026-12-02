import pytest
from pydantic import ValidationError

from kant4.shared_model.types.base import ContractModel
from tests.shared_model.helpers import assign_attribute


class SampleContract(ContractModel):
    name: str


def test_rejects_assignment_to_frozen_model() -> None:
    sample = SampleContract(name="before")
    with pytest.raises(ValidationError):
        assign_attribute(sample, "name", "after")
    assert sample.name == "before"


def test_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError):
        SampleContract.model_validate({"name": "sample", "unexpected": 1})


def test_keeps_declared_fields() -> None:
    assert SampleContract.model_validate({"name": "sample"}).name == "sample"
