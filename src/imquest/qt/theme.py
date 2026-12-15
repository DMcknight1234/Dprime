"""Light and dark themes (Fusion style + palette; no third-party theme package needed)."""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication


@dataclass(frozen=True)
class Theme:
    name: str
    window: str
    base: str
    alt_base: str
    text: str
    muted: str
    button: str
    border: str
    highlight: str
    highlight_text: str
    plot_bg: str
    plot_fg: str
    roi: str
    accents: tuple[str, ...]
    error_bg: str
    warning_bg: str


DARK = Theme("dark", window="#2b2d31", base="#1e1f22", alt_base="#25272b", text="#e6e6e6", muted="#9aa0a6",
             button="#383b40", border="#43464d", highlight="#3d7eff", highlight_text="#ffffff",
             plot_bg="#1e1f22", plot_fg="#c8c8c8", roi="#ffd400",
             accents=("#4aa3ff", "#ff9f43", "#2ecc71", "#e56b6f", "#b388ff"),
             error_bg="#6b2a2a", warning_bg="#6b5a1f")
LIGHT = Theme("light", window="#f2f3f5", base="#ffffff", alt_base="#f7f8fa", text="#1f2328", muted="#667085",
              button="#e6e8ec", border="#c9ccd2", highlight="#2563eb", highlight_text="#ffffff",
              plot_bg="#ffffff", plot_fg="#333333", roi="#d97706",
              accents=("#1f77b4", "#e8590c", "#2b8a3e", "#c92a2a", "#7048e8"),
              error_bg="#fde2e2", warning_bg="#fff3cd")
THEMES = {"dark": DARK, "light": LIGHT}


def apply_theme(app: QApplication, theme: Theme) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    c = QColor
    for role, col in ((QPalette.ColorRole.Window, theme.window), (QPalette.ColorRole.WindowText, theme.text),
                      (QPalette.ColorRole.Base, theme.base), (QPalette.ColorRole.AlternateBase, theme.alt_base),
                      (QPalette.ColorRole.Text, theme.text), (QPalette.ColorRole.Button, theme.button),
                      (QPalette.ColorRole.ButtonText, theme.text), (QPalette.ColorRole.ToolTipBase, theme.base),
                      (QPalette.ColorRole.ToolTipText, theme.text), (QPalette.ColorRole.Highlight, theme.highlight),
                      (QPalette.ColorRole.HighlightedText, theme.highlight_text),
                      (QPalette.ColorRole.PlaceholderText, theme.muted)):
        pal.setColor(role, c(col))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText, QPalette.ColorRole.WindowText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, c(theme.muted))
    app.setPalette(pal)
    app.setStyleSheet(f"""
        QTabBar::tab {{ padding: 8px 22px; margin-right: 2px; border: 1px solid {theme.border};
                        border-bottom: none; border-top-left-radius: 5px; border-top-right-radius: 5px;
                        background: {theme.window}; }}
        QTabBar::tab:selected {{ background: {theme.base}; font-weight: 600; }}
        QTabWidget::pane {{ border: 1px solid {theme.border}; }}
        QGroupBox {{ border: 1px solid {theme.border}; border-radius: 6px; margin-top: 10px; padding-top: 8px; }}
        QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {theme.muted}; }}
        QPushButton {{ padding: 6px 12px; border: 1px solid {theme.border}; border-radius: 5px;
                       background: {theme.button}; }}
        QPushButton:hover {{ border-color: {theme.highlight}; }}
        QPushButton:disabled {{ color: {theme.muted}; }}
        QPushButton#primary {{ background: {theme.highlight}; color: {theme.highlight_text}; border: none;
                               font-weight: 600; padding: 8px 12px; }}
        QHeaderView::section {{ background: {theme.button}; border: none; padding: 4px 6px; }}
        QTableWidget {{ gridline-color: {theme.border}; border: 1px solid {theme.border}; }}
        QLabel#muted {{ color: {theme.muted}; }}
        QSplitter::handle {{ background: {theme.border}; }}
    """)
