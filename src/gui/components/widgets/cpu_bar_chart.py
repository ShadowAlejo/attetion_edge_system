"""Barras visuales de carga por cada núcleo físico/lógico."""
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QProgressBar, QLabel
from typing import List


class CpuBarChart(QWidget):
    def __init__(self, num_cores: int, parent=None):
        super().__init__(parent)
        self.layout = QVBoxLayout(self)
        self.bars: List[QProgressBar] = []

        for i in range(num_cores):
            row_label = QLabel(f"Núcleo {i}")
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            self.layout.addWidget(row_label)
            self.layout.addWidget(bar)
            self.bars.append(bar)

    def update_values(self, cpu_per_core: List[float]):
        for i, value in enumerate(cpu_per_core):
            if i < len(self.bars):
                self.bars[i].setValue(int(value))