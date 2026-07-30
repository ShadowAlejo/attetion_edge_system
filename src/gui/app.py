"""Ventana principal: QMainWindow, contenedor de pestañas y hoja de estilo."""
from PyQt6.QtWidgets import QMainWindow, QTabWidget
from src.gui.styles import DARK_INDUSTRIAL_QSS
from src.gui.components.tab_attention import TabAttention
from src.gui.components.tab_system import TabSystem
from src.gui.threads.video_thread import VideoThread
from src.gui.threads.monitor_thread import MonitorThread
from src.gui.threads.websocket_thread import WebsocketThread
from src.system_monitor.hardware_collector import HardwareCollector


class MainWindow(QMainWindow):
    def __init__(self, pipeline, config: dict):
        super().__init__()
        self.setWindowTitle("Attention Edge System - Monitor de Atención")
        self.resize(1400, 900)
        self.setStyleSheet(DARK_INDUSTRIAL_QSS)

        self.pipeline = pipeline
        self.config = config

        self.tabs = QTabWidget()
        self.tab_attention = TabAttention()
        self.tab_system = TabSystem()
        self.tabs.addTab(self.tab_attention, "Atención")
        self.tabs.addTab(self.tab_system, "Sistema")
        self.setCentralWidget(self.tabs)

        self._init_threads()

    def _init_threads(self):
        hw_conf = self.config["hardware"]
        self.video_thread = VideoThread(
            camera_index=hw_conf["camera_index"],
            pipeline=self.pipeline,
            target_fps=hw_conf["target_fps"]
        )
        self.video_thread.frame_ready.connect(self._on_frame_ready)
        self.video_thread.error_occurred.connect(self._on_error)
        self.video_thread.start()

        self.hardware_collector = HardwareCollector(gpu_device_id=hw_conf.get("gpu_device_id", 0))
        self.monitor_thread = MonitorThread(
            self.hardware_collector,
            interval_ms=self.config["telemetry"]["sampling_interval_ms"]
        )
        self.monitor_thread.telemetry_ready.connect(self.tab_system.update_telemetry)
        self.monitor_thread.start()

        dashboard_conf = self.config.get("dashboard", {"host": "0.0.0.0", "port": 8765})
        self.ws_thread = WebsocketThread(host=dashboard_conf["host"], port=dashboard_conf["port"])
        self.ws_thread.start()

    def _on_frame_ready(self, frame, metrics):
        self.tab_attention.update_video(frame, metrics)
        self.tab_system.update_balancer(
            metrics.get("c_vis", 0), metrics.get("avg_stride_k", 0), metrics.get("fps", 0)
        )
        # Enviar métricas reales al dashboard HTML
        if hasattr(self, 'ws_thread'):
            self.ws_thread.broadcast_metrics(metrics)

    def _on_error(self, message: str):
        self.tab_attention.alert_banner.show_alert(message)

    def closeEvent(self, event):
        self.video_thread.stop()
        self.monitor_thread.stop()
        if hasattr(self, 'ws_thread'):
            self.ws_thread.stop()
        self.hardware_collector.shutdown()
        event.accept()