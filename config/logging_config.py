"""Formateador de logs de auditoría y alertas en local."""
import logging
import os
from logging.handlers import RotatingFileHandler


def _ensure_dir(path: str) -> None:
    d = os.path.dirname(path)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)


def setup_logging(audit_log_path: str = "logs/audit.log",
                   alert_log_path: str = "logs/alerts.log",
                   level: str = "INFO") -> None:
    """Configura loggers separados para auditoría general y alertas críticas."""
    _ensure_dir(audit_log_path)
    _ensure_dir(alert_log_path)

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root.addHandler(console)

    audit_handler = RotatingFileHandler(audit_log_path, maxBytes=5_000_000, backupCount=5)
    audit_handler.setFormatter(fmt)
    audit_handler.setLevel(logging.INFO)
    root.addHandler(audit_handler)

    alert_logger = logging.getLogger("alerts")
    alert_handler = RotatingFileHandler(alert_log_path, maxBytes=2_000_000, backupCount=5)
    alert_handler.setFormatter(fmt)
    alert_handler.setLevel(logging.WARNING)
    alert_logger.addHandler(alert_handler)
    alert_logger.propagate = True


def get_alert_logger() -> logging.Logger:
    return logging.getLogger("alerts")