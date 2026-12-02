import pytest
from pydantic import BaseModel

from kant4.shared_model import types
from kant4.shared_model.types.base import ContractModel


def list_exported_models() -> list[type[BaseModel]]:
    exported_objects: list[object] = [getattr(types, name) for name in types.__all__]
    return [
        exported
        for exported in exported_objects
        if isinstance(exported, type) and issubclass(exported, BaseModel)
    ]


def test_every_exported_name_is_importable() -> None:
    assert [name for name in types.__all__ if not hasattr(types, name)] == []


def test_exports_contract_models() -> None:
    assert len(list_exported_models()) > 0


@pytest.mark.parametrize("model_class", list_exported_models())
def test_exported_model_derives_from_contract_model(
    model_class: type[BaseModel],
) -> None:
    assert issubclass(model_class, ContractModel)


@pytest.mark.parametrize("model_class", list_exported_models())
def test_exported_model_is_frozen_and_forbids_extra_fields(
    model_class: type[BaseModel],
) -> None:
    assert model_class.model_config.get("frozen") is True
    assert model_class.model_config.get("extra") == "forbid"
