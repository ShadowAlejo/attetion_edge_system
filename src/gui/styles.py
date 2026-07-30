"""Hoja de estilo QSS - Diseño Industrial Dark Mode."""

DARK_INDUSTRIAL_QSS = """
QMainWindow {
    background-color: #1a1d21;
}
QTabWidget::pane {
    border: 1px solid #33383e;
    background-color: #22262b;
}
QTabBar::tab {
    background-color: #22262b;
    color: #b0b8c1;
    padding: 10px 20px;
    border: 1px solid #33383e;
    font-family: 'Consolas', monospace;
    font-size: 11pt;
}
QTabBar::tab:selected {
    background-color: #2f7d5c;
    color: #ffffff;
}
QLabel {
    color: #d5dce3;
    font-family: 'Segoe UI', sans-serif;
}
QLabel#titleLabel {
    font-size: 14pt;
    font-weight: bold;
    color: #4fd18b;
}
QProgressBar {
    border: 1px solid #33383e;
    border-radius: 4px;
    background-color: #14171a;
    text-align: center;
    color: #d5dce3;
}
QProgressBar::chunk {
    background-color: #4fd18b;
}
QFrame#alertBanner {
    background-color: #b23b3b;
    border-radius: 6px;
    padding: 8px;
}
"""