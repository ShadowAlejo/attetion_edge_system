"""Serialización de telemetría en formato JSON (con soporte opcional Protobuf)."""
import json
from dataclasses import asdict
from typing import Any, Dict


class TelemetrySerializer:
    def __init__(self, export_format: str = "json"):
        self.export_format = export_format

    def serialize(self, snapshot: Any) -> str:
        if self.export_format == "json":
            return json.dumps(asdict(snapshot), default=str)
        raise NotImplementedError(f"Formato '{self.export_format}' no soportado aún; use 'json'.")

    def to_dict(self, snapshot: Any) -> Dict:
        return asdict(snapshot)