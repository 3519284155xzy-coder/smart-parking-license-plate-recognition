"""Qt styles kept separate from widget construction and event handling."""

MAIN_WINDOW_STYLE = """
QMainWindow {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #E8F4FD,
        stop:0.5 #64B5F6,
        stop:1 #E8F4FD
    );
}
"""

NAV_BUTTON_STYLE = """
QPushButton {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #FF6B35,
        stop:0.5 #E55A2B,
        stop:1 #D1451E
    );
    color: white;
    border: 2px solid #B73E1A;
    border-radius: 15px;
    padding: 15px;
    margin: 8px;
    text-align: center;
    font-weight: bold;
}
QPushButton:hover {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #FF8A65,
        stop:0.5 #FF6B35,
        stop:1 #E55A2B
    );
    border: 2px solid #FF8A65;
}
QPushButton:pressed {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #E55A2B,
        stop:0.5 #D1451E,
        stop:1 #B73E1A
    );
    border: 2px solid #D1451E;
}
"""

NAV_ACTIVE_STYLE = """
QPushButton {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #D1451E,
        stop:0.5 #B73E1A,
        stop:1 #8B2E1A
    );
    color: white;
    border: 2px solid #8B2E1A;
    border-radius: 15px;
    padding: 15px;
    margin: 8px;
    text-align: center;
    font-weight: bold;
}
"""

ALGORITHM_GROUP_STYLE = """
QGroupBox {
    font-size: 14px;
    font-weight: bold;
    color: #2c3e50;
    border: 2px solid #3498db;
    border-radius: 12px;
    margin-top: 12px;
    padding-top: 12px;
    background: qlineargradient(
        x1:0, y1:0, x2:0, y2:1,
        stop:0 rgba(52, 152, 219, 0.08),
        stop:1 rgba(52, 152, 219, 0.03)
    );
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 8px;
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:0,
        stop:0 #3498db,
        stop:1 #2980b9
    );
    color: white;
    border-radius: 6px;
    font-weight: bold;
}
"""

ALGORITHM_DESCRIPTION_STYLE = """
color: #7f8c8d;
font-size: 10px;
font-style: italic;
padding: 4px;
background: rgba(255, 255, 255, 0.8);
border-radius: 5px;
border: 1px solid #bdc3c7;
"""

ALGORITHM_COMBO_STYLE = """
QComboBox {
    border: 2px solid #3498db;
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 12px;
    font-weight: bold;
    background: qlineargradient(
        x1:0, y1:0, x2:0, y2:1,
        stop:0 #ffffff,
        stop:1 #f8f9fa
    );
    min-height: 20px;
    color: #2c3e50;
    text-align: center;
}
QComboBox:hover {
    border: 2px solid #2980b9;
    background: qlineargradient(
        x1:0, y1:0, x2:0, y2:1,
        stop:0 #f8f9fa,
        stop:1 #e9ecef
    );
}
QComboBox::drop-down {
    border: none;
    width: 20px;
}
QComboBox::down-arrow {
    image: none;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid #3498db;
    margin-right: 5px;
}
QComboBox QAbstractItemView {
    border: 2px solid #3498db;
    border-radius: 8px;
    background: white;
    selection-background-color: #3498db;
    selection-color: white;
    padding: 6px;
    font-size: 12px;
}
QComboBox QAbstractItemView::item {
    text-align: center;
    padding: 4px;
}
"""

ACTION_BUTTON_STYLES = {
    "image": """
QPushButton {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #4facfe,
        stop:1 #00f2fe
    );
    color: white;
    border: none;
    border-radius: 8px;
    padding: 8px;
    font-weight: bold;
}
QPushButton:hover {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #00f2fe,
        stop:1 #4facfe
    );
}
""",
    "video": """
QPushButton {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #4CAF50,
        stop:1 #2E7D32
    );
    color: white;
    border: none;
    border-radius: 8px;
    padding: 8px;
    font-weight: bold;
}
QPushButton:hover {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #2E7D32,
        stop:1 #4CAF50
    );
}
""",
    "camera": """
QPushButton {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #FF9800,
        stop:1 #E65100
    );
    color: white;
    border: none;
    border-radius: 8px;
    padding: 8px;
    font-weight: bold;
}
QPushButton:hover {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #E65100,
        stop:1 #FF9800
    );
}
""",
    "switch": """
QPushButton {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #9C27B0,
        stop:1 #6A1B9A
    );
    color: white;
    border: none;
    border-radius: 8px;
    padding: 8px;
    font-weight: bold;
    margin-top: 8px;
}
QPushButton:hover {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #6A1B9A,
        stop:1 #9C27B0
    );
}
""",
}

MODEL_STATUS_STYLE = """
QLabel {
    color: #27ae60;
    padding: 8px;
    background-color: white;
    border-radius: 5px;
    border: 1px solid #2ECC71;
    margin: 2px;
}
"""

DETECTION_COUNT_STYLE = """
QLabel {
    color: #27AE60;
    padding: 8px;
    background-color: white;
    border-radius: 5px;
    border: 1px solid #2ECC71;
    margin: 2px;
}
"""

SUCCESS_RATE_STYLE = """
QLabel {
    color: #2980B9;
    padding: 8px;
    background-color: white;
    border-radius: 5px;
    border: 1px solid #3498DB;
    margin: 2px;
}
"""

INFO_LABEL_STYLE = """
QLabel {
    color: #2c3e50;
    padding: 8px;
    background: white;
    border-radius: 5px;
    border: 1px solid #bdc3c7;
    margin: 2px;
}
"""

ORIGINAL_IMAGE_STYLE = """
QLabel {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #2c3e50,
        stop:0.5 #34495e,
        stop:1 #2c3e50
    );
    border: 2px solid #3498db;
    border-radius: 10px;
    color: #ecf0f1;
    font: bold 16px "微软雅黑";
}
"""

PLATE_IMAGE_STYLE = """
QLabel {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #2c3e50,
        stop:0.5 #34495e,
        stop:1 #2c3e50
    );
    border: 2px solid #e74c3c;
    border-radius: 10px;
    color: #ecf0f1;
    font: bold 14px "微软雅黑";
}
"""

RESULT_CONTAINER_STYLE = """
QWidget {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #ecf0f1,
        stop:0.5 #bdc3c7,
        stop:1 #ecf0f1
    );
    border: 2px solid #95a5a6;
    border-radius: 15px;
    margin: 5px;
}
"""

RESULT_LABEL_STYLE = """
color: #e74c3c;
padding: 5px;
background: rgba(255, 255, 255, 0.8);
border-radius: 6px;
border: 2px solid #e74c3c;
"""

EXIT_BUTTON_STYLE = """
QPushButton {
    background-color: #c0392b;
}
"""
