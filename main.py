"""Punto de entrada de la aplicación Attention Edge System."""
import sys
import yaml
from PyQt6.QtWidgets import QApplication

from config.logging_config import setup_logging
from src.pipeline import AttentionPipeline
from src.gui.app import MainWindow


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    system_config = load_yaml("config/system_config.yaml")
    model_config = load_yaml("config/model_config.yaml")

    setup_logging(
        audit_log_path=system_config["logging"]["audit_log_path"],
        alert_log_path=system_config["logging"]["alert_log_path"],
        level=system_config["logging"]["level"]
    )

    app = QApplication(sys.argv)

    pipeline = AttentionPipeline(system_config, model_config)
    window = MainWindow(pipeline, system_config)
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()