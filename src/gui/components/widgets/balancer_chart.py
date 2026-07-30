"""Gráficos temporales de C_vis, Stride K y FPS en tiempo real."""
import pyqtgraph as pg
from PyQt6.QtWidgets import QWidget, QVBoxLayout
from collections import deque


class BalancerChart(QWidget):
    def __init__(self, history_size: int = 100, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)

        self.plot_widget = pg.PlotWidget(background="#14171a")
        self.plot_widget.addLegend()
        self.plot_widget.setLabel("left", "Valor")
        self.plot_widget.setLabel("bottom", "Frame")
        layout.addWidget(self.plot_widget)

        self.history_size = history_size
        self.c_vis_data = deque(maxlen=history_size)
        self.stride_data = deque(maxlen=history_size)
        self.fps_data = deque(maxlen=history_size)

        self.curve_c_vis = self.plot_widget.plot(pen="g", name="C_vis")
        self.curve_stride = self.plot_widget.plot(pen="y", name="Stride K")
        self.curve_fps = self.plot_widget.plot(pen="c", name="FPS")

    def update_values(self, c_vis: float, stride_k: float, fps: float):
        self.c_vis_data.append(c_vis)
        self.stride_data.append(stride_k)
        self.fps_data.append(fps)

        x = list(range(len(self.c_vis_data)))
        self.curve_c_vis.setData(x, list(self.c_vis_data))
        self.curve_stride.setData(x, list(self.stride_data))
        self.curve_fps.setData(x, list(self.fps_data))