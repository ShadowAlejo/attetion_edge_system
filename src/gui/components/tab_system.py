"""PESTAÑA 2: Carga de CPU (núcleos), GPU y Estado del Balanceador."""
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel
from src.gui.components.widgets.cpu_bar_chart import CpuBarChart
from src.gui.components.widgets.gpu_gauge import GpuGauge
from src.gui.components.widgets.balancer_chart import BalancerChart
import psutil


class TabSystem(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)

        left_col = QVBoxLayout()
        left_col.addWidget(QLabel("CPU por núcleo"))
        self.cpu_chart = CpuBarChart(num_cores=psutil.cpu_count(logical=True))
        left_col.addWidget(self.cpu_chart)

        mid_col = QVBoxLayout()
        mid_col.addWidget(QLabel("GPU"))
        self.gpu_gauge = GpuGauge()
        mid_col.addWidget(self.gpu_gauge)

        right_col = QVBoxLayout()
        right_col.addWidget(QLabel("Balanceador Edge (C_vis / Stride K / FPS)"))
        self.balancer_chart = BalancerChart()
        right_col.addWidget(self.balancer_chart)

        layout.addLayout(left_col)
        layout.addLayout(mid_col)
        layout.addLayout(right_col)

    def update_telemetry(self, snapshot):
        self.cpu_chart.update_values(snapshot.cpu_per_core)
        self.gpu_gauge.update_values(snapshot.gpu_util, snapshot.gpu_mem_used_mb,
                                       snapshot.gpu_mem_total_mb, snapshot.gpu_temp_c)

    def update_balancer(self, c_vis: float, stride_k: float, fps: float):
        self.balancer_chart.update_values(c_vis, stride_k, fps)