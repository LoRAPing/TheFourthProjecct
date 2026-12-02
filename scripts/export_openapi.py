import sys
from pathlib import Path

from kant4.app.api import export_openapi_document

OPENAPI_PATH = Path(__file__).resolve().parents[1] / "contracts" / "openapi.json"


def export_contract_openapi() -> None:
    export_openapi_document(OPENAPI_PATH)
    sys.stdout.write(f"wrote {OPENAPI_PATH}\n")


if __name__ == "__main__":
    export_contract_openapi()
