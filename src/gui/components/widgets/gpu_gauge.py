"""Indicadores tipo dial/gauge de GPU, VRAM y Temperatura."""
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QLabel, QProgressBar
from typing import Optional


class GpuGauge(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)

        self.util_label = QLabel("GPU Uso: N/A")
        self.util_bar = QProgressBar()
        self.util_bar.setRange(0, 100)

        self.mem_label = QLabel("VRAM: N/A")
        self.mem_bar = QProgressBar()
        self.mem_bar.setRange(0, 100)

        self.temp_label = QLabel("Temperatura: N/A")

        for w in (self.util_label, self.util_bar, self.mem_label, self.mem_bar, self.temp_label):
            layout.addWidget(w)

    def update_values(self, gpu_util: Optional[float], mem_used: Optional[float],
                       mem_total: Optional[float], temp_c: Optional[float]):
        if gpu_util is not None:
            self.util_bar.setValue(int(gpu_util))
            self.util_label.setText(f"GPU Uso: {gpu_util:.0f}%")
        if mem_used is not None and mem_total:
            pct = int((mem_used / mem_total) * 100)
            self.mem_bar.setValue(pct)
            self.mem_label.setText(f"VRAM: {mem_used:.0f}MB / {mem_total:.0f}MB")
        if temp_c is not None:
            self.temp_label.setText(f"Temperatura: {temp_c:.0f}°C")