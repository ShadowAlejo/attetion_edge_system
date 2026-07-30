"""Punto de entrada de la aplicación Attention Edge System."""
import os
import sys
import webbrowser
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

    # Abrir automáticamente el dashboard HTML en el navegador predeterminado
    dashboard_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "dashboard", "index.html"))
    
    # Extraer config
    host = system_config.get("dashboard", {}).get("host", "127.0.0.1")
    if host == "0.0.0.0":
        host = "127.0.0.1"
    port = system_config.get("dashboard", {}).get("port", 8765)
    
    # Generar un config.js local para que app.js lo lea
    config_js_path = os.path.join(os.path.dirname(__file__), "dashboard", "config.js")
    with open(config_js_path, "w", encoding="utf-8") as f:
        f.write(f'window.APP_CONFIG = {{ host: "{host}", port: {port} }};\n')
    
    # Reemplazar la barra invertida en Windows para URLs correctas
    dashboard_url = dashboard_path.replace("\\", "/")
    webbrowser.open(f"file:///{dashboard_url}")

    sys.exit(app.exec())


if __name__ == "__main__":
    main()