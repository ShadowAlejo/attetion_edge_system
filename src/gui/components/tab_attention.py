"""PESTAÑA 1: Video en Vivo + Overlays + Métricas de Atención."""
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel
from src.gui.components.widgets.video_widget import VideoWidget
from src.gui.components.alert_banner import AlertBanner


class TabAttention(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)

        self.alert_banner = AlertBanner()
        layout.addWidget(self.alert_banner)

        self.video_widget = VideoWidget()
        layout.addWidget(self.video_widget)

        metrics_layout = QHBoxLayout()
        self.fps_label = QLabel("FPS: --")
        self.persons_label = QLabel("Personas detectadas: --")
        self.avg_attention_label = QLabel("Atención promedio: --")
        for lbl in (self.fps_label, self.persons_label, self.avg_attention_label):
            metrics_layout.addWidget(lbl)
        layout.addLayout(metrics_layout)

    def update_video(self, frame_annotated, metrics: dict):
        self.video_widget.update_frame(frame_annotated)
        self.fps_label.setText(f"FPS: {metrics.get('fps', 0):.1f}")
        self.persons_label.setText(f"Personas detectadas: {metrics.get('n_pers', 0)}")
        self.avg_attention_label.setText(
            f"Atención promedio: {metrics.get('avg_attention', 0):.1f}%")

        critical_events = [e for e in metrics.get("events", []) if e.level.value == "critical"]
        if critical_events:
            self.alert_banner.show_alert(
                f"ALERTA: {critical_events[0].reason} (ID {critical_events[0].track_id})")