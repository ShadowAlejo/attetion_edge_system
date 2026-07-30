"""Hilo muestreador periódico de telemetría de hardware (100 ms)."""
from PyQt6.QtCore import QThread, pyqtSignal
import time


class MonitorThread(QThread):
    telemetry_ready = pyqtSignal(object)  # HardwareSnapshot

    def __init__(self, hardware_collector, interval_ms: int = 100):
        super().__init__()
        self.hardware_collector = hardware_collector
        self.interval_s = interval_ms / 1000.0
        self._running = False

    def run(self):
        self._running = True
        while self._running:
            snapshot = self.hardware_collector.collect()
            self.telemetry_ready.emit(snapshot)
            time.sleep(self.interval_s)

    def stop(self):
        self._running = False
        self.wait()