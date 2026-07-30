"""Banner flotante para alertas críticas de inatención."""
from PyQt6.QtWidgets import QFrame, QLabel, QHBoxLayout
from PyQt6.QtCore import QTimer


class AlertBanner(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("alertBanner")
        self.layout = QHBoxLayout(self)
        self.message_label = QLabel("")
        self.layout.addWidget(self.message_label)
        self.hide()

        self._hide_timer = QTimer()
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self.hide)

    def show_alert(self, message: str, duration_ms: int = 4000):
        self.message_label.setText(message)
        self.show()
        self._hide_timer.start(duration_ms)