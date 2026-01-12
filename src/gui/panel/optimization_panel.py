"""
SAM 결과 이미지 표시 및 최적화 컨트롤 패널
RenderingPanel과 동일한 레이아웃 구조 적용
"""

import json
import os
from datetime import datetime
from PyQt6.QtWidgets import (QHBoxLayout, QLabel, QPushButton, 
                           QSlider, QButtonGroup, QFileDialog, QSizePolicy, QMessageBox)
from PyQt6.QtCore import pyqtSignal, Qt
from PyQt6.QtGui import QPixmap, QImage
from src.gui.panel.base_panel import BasePanel


class OptimizationPanel(BasePanel):
    """SAM 결과 이미지 표시 및 최적화 컨트롤 패널"""
    
    # 시그널 정의
    set_mode_changed = pyqtSignal(bool)
    point_type_changed = pyqtSignal(str)
    run_optimization = pyqtSignal(float)
    check_sam = pyqtSignal()
    points_updated = pyqtSignal(list)

    def __init__(self):
        self.is_set_mode = False
        self.current_point_type = "positive"
        self.picked_points = [] 
        
        super().__init__("Optimization & SAM", collapsible=False)

    def setup_content(self):
        """RenderingPanel과 완벽하게 대칭을 이루도록 레이아웃 조정"""
        # 0. 메인 컨텐츠 레이아웃 간격 통일
        self.content_layout.setContentsMargins(0, 0, 0, 0)

        # 1. 헤더 영역 (RenderingPanel과 동일)
        header_layout = QHBoxLayout()
        self.title_label = QLabel("🎯 SAM & Optimization")
        self.title_label.setStyleSheet("font-size: 18px; font-weight: bold; padding: 10px;")
        header_layout.addWidget(self.title_label)
        header_layout.addStretch()
        self.content_layout.addLayout(header_layout)
        
        # 2. SAM Canvas (RenderingPanel의 render_container와 동일 스타일)
        self.image_display = QLabel("No Image Loaded")
        self.image_display.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_display.setStyleSheet("background-color: #000000; border: 1px solid #444; border-radius: 4px;")
        self.image_display.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.content_layout.addWidget(self.image_display, stretch=1)
        
        # 공통 버튼 스타일 (높이 34px로 통일)
        base_btn_style = "QPushButton { height: 34px; font-weight: bold; padding: 0 10px; }"
        toggle_btn_style = base_btn_style + """
            QPushButton:checked#set_btn { background-color: #555; color: white; }
            QPushButton:checked#pos_btn { background-color: #2196F3; color: white; }
            QPushButton:checked#neg_btn { background-color: #FF9800; color: white; }
        """

        # --- 3. Mode & Type Selection (RenderingPanel의 Zoom Control 행과 대응) ---
        point_group, point_layout = self.create_group_box("", "horizontal")
        point_layout.setContentsMargins(10, 5, 10, 5)
        point_layout.setSpacing(5)
        
        self.set_btn = QPushButton("Enable Set Mode")
        self.set_btn.setObjectName("set_btn")
        self.set_btn.setCheckable(True)
        self.set_btn.setStyleSheet(toggle_btn_style)
        
        self.pos_btn = QPushButton("Positive")
        self.pos_btn.setObjectName("pos_btn")
        self.pos_btn.setCheckable(True)
        self.pos_btn.setChecked(True)
        self.pos_btn.setEnabled(False)
        self.pos_btn.setStyleSheet(toggle_btn_style)
        
        self.neg_btn = QPushButton("Negative")
        self.neg_btn.setObjectName("neg_btn")
        self.neg_btn.setCheckable(True)
        self.neg_btn.setEnabled(False)
        self.neg_btn.setStyleSheet(toggle_btn_style)
        
        self.check_btn = QPushButton("🔍 Check")
        self.check_btn.setStyleSheet(base_btn_style)

        self.type_group = QButtonGroup(self)
        self.type_group.addButton(self.pos_btn)
        self.type_group.addButton(self.neg_btn)

        for btn in [self.set_btn, self.pos_btn, self.neg_btn, self.check_btn]:
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            point_layout.addWidget(btn)
            
        self.content_layout.addWidget(point_group)
        
        # --- 4. Optimization Slider (RenderingPanel의 Sampling Rate 행과 대응) ---
        opt_group, opt_layout = self.create_group_box("", "horizontal")
        opt_layout.setContentsMargins(10, 0, 10, 0)
        opt_layout.setSpacing(10)
        
        opt_layout.addWidget(QLabel("🔬 Threshold:"))
        
        self.thresh_slider = QSlider(Qt.Orientation.Horizontal)
        self.thresh_slider.setRange(0, 1000)
        self.thresh_slider.setValue(500)
        opt_layout.addWidget(self.thresh_slider, stretch=1) 
        
        self.thresh_label = QLabel("0.50x")
        self.thresh_label.setFixedWidth(45)
        self.thresh_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        opt_layout.addWidget(self.thresh_label)
        
        # RUN 버튼을 슬라이더 행 끝에 배치하여 RenderingPanel과 균형을 맞춤
        self.run_btn = QPushButton("🚀 RUN")
        self.run_btn.setFixedWidth(90)
        self.run_btn.setStyleSheet("QPushButton { height: 25px; background-color: #2E7D32; color: white; font-weight: bold; border-radius: 4px; }")
        opt_layout.addWidget(self.run_btn)
        
        self.content_layout.addWidget(opt_group)
        
        # --- 5. Data Management (RenderingPanel의 Save & Camera 행과 대응) ---
        save_group, save_layout = self.create_group_box("", "horizontal")
        save_layout.setContentsMargins(10, 5, 10, 5)
        save_layout.setSpacing(8)
        
        self.save_btn = QPushButton("💾 Save Pts")
        self.load_btn = QPushButton("📥 Load Pts")
        self.clear_btn = QPushButton("🗑 Clear")
        
        for btn in [self.save_btn, self.load_btn, self.clear_btn]:
            btn.setStyleSheet(base_btn_style)
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            save_layout.addWidget(btn)
            
        self.content_layout.addWidget(save_group)

        initial_image_path = "./resources/Rendered_Image/render_20260111_203805_current.png" # 원하는 경로
        if os.path.exists(initial_image_path):
            # 약간의 지연(0.1초)을 주어 레이아웃 크기가 잡힌 후 이미지를 그리게 함
            from PyQt6.QtCore import QTimer
            QTimer.singleShot(100, lambda: self.set_image_by_path(initial_image_path))

        # 1. 모드 및 포인트 타입 버튼 연결
        self.set_btn.toggled.connect(self.on_set_mode_toggled)
        self.pos_btn.clicked.connect(lambda: self.change_point_type("positive"))
        self.neg_btn.clicked.connect(lambda: self.change_point_type("negative"))
        self.run_btn.clicked.connect(self.on_run_clicked)
        self.thresh_slider.valueChanged.connect(self.on_thresh_changed)

        # 2. 데이터 관리 버튼 연결 (Save, Load, Clear)
        self.save_btn.clicked.connect(self.save_points)
        self.load_btn.clicked.connect(self.load_points)
        self.clear_btn.clicked.connect(self.clear_points)
        
        # 3. Check 버튼 연결 (필요 시 시그널 발생)
        self.check_btn.clicked.connect(lambda: self.check_sam.emit())


    def set_image_by_path(self, file_path):
        """파일 경로를 받아 이미지를 로드하고 표시"""
        if os.path.exists(file_path):
            # 1. 경로로부터 QImage 생성
            qimage = QImage(file_path)
            if not qimage.isNull():
                # 2. 기존에 만들어둔 update_image 재활용
                self.update_image(qimage)
            else:
                self.image_display.setText("Invalid Image File")
        else:
            self.image_display.setText("File Not Found")
    # --- 핸들러 및 기능 ---

    def on_set_mode_toggled(self, checked):
        self.set_btn.setText("STOP Set Mode" if checked else "Enable Set Mode")
        self.pos_btn.setEnabled(checked)
        self.neg_btn.setEnabled(checked)
        
        # 시그널만 보냄 (실제 초기화는 MainWindow가 수행)
        self.set_mode_changed.emit(checked)

    def change_point_type(self, p_type):
        self.current_point_type = p_type
        self.pos_btn.setChecked(p_type == "positive")
        self.neg_btn.setChecked(p_type == "negative")
        self.point_type_changed.emit(p_type)

    def on_thresh_changed(self, value):
        self.thresh_label.setText(f"{value / 1000.0:.2f}x")

    def on_run_clicked(self):
        self.run_optimization.emit(self.thresh_slider.value() / 1000.0)

    def clear_points(self):
        if not self.picked_points: 
            return
        reply = QMessageBox.question(self, 'Clear', '모든 포인트를 삭제하시겠습니까?',
                                   QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if reply == QMessageBox.StandardButton.Yes:
            self.picked_points = []
            self.points_updated.emit([])
            self.emit_status("Points cleared.")

    def save_points(self):
        """포인트 저장: points_YYYYMMDD_HHMMSS.json 형식"""
        if not self.picked_points:
            QMessageBox.warning(self, "Warning", "저장할 포인트가 없습니다.")
            return

        # 경로 및 파일명 생성
        default_path = "./resources/Points"
        if not os.path.exists(default_path):
            os.makedirs(default_path)
            
        # 현재 시간 기반 파일명 생성
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_file = os.path.join(default_path, f"points_{timestamp}.json")

        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Points", default_file, "JSON Files (*.json);;All Files (*)"
        )
        
        if file_path:
            try:
                with open(file_path, 'w') as f:
                    json.dump(list(set(self.picked_points)), f, indent=4)
                self.emit_status(f"Saved: {os.path.basename(file_path)}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"저장 실패: {e}")

    def load_points(self):
        """포인트 로드"""
        default_path = "./resources/Points"
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Load Points", default_path, "JSON Files (*.json);;All Files (*)"
        )
        
        if file_path:
            try:
                with open(file_path, 'r') as f:
                    self.picked_points = json.load(f)
                self.points_updated.emit(self.picked_points)
                self.emit_status(f"Loaded {len(self.picked_points)} points.")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"로드 실패: {e}")

    def update_image(self, qimage):
        pixmap = QPixmap.fromImage(qimage)
        scaled_pixmap = pixmap.scaled(self.image_display.size(), 
                                    Qt.AspectRatioMode.KeepAspectRatio, 
                                    Qt.TransformationMode.SmoothTransformation)
        self.image_display.setPixmap(scaled_pixmap)