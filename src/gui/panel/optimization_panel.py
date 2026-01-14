import json
import os
import numpy as np
from datetime import datetime
from PyQt6.QtWidgets import (QHBoxLayout, QLabel, QPushButton, 
                           QSlider, QButtonGroup, QFileDialog, QSizePolicy, QMessageBox, QDoubleSpinBox)
from PyQt6.QtCore import pyqtSignal, Qt
from PyQt6.QtGui import QPixmap, QImage
from src.gui.panel.base_panel import BasePanel
from src.core.tf_optimizer import TFOptimizer

class OptimizationPanel(BasePanel):
    """SAM 결과 이미지 표시 및 최적화 컨트롤 패널"""
    
    # 시그널 정의
    set_mode_changed = pyqtSignal(bool)
    point_type_changed = pyqtSignal(str)
    
    # [수정] 최적화 실행 시그널은 내부에서 처리하므로 외부 전달용 시그널은 선택적
    # run_optimization = pyqtSignal(float) 
    
    check_sam = pyqtSignal()
    points_updated = pyqtSignal(list)
    
    # [NEW] TF 변경 요청 시그널 (MainWindow -> TFPanel로 전달)
    tf_update_requested = pyqtSignal(list)

    def __init__(self):
        self.is_set_mode = False
        self.current_point_type = "positive"
        self.picked_points = [] 
        
        super().__init__("Optimization & SAM", collapsible=False)

    def setup_content(self):
        """RenderingPanel과 완벽하게 대칭을 이루도록 레이아웃 조정"""
        self.content_layout.setContentsMargins(0, 0, 0, 0)

        # 1. 헤더 영역
        header_layout = QHBoxLayout()
        self.title_label = QLabel("🎯 SAM & Optimization")
        self.title_label.setStyleSheet("font-size: 18px; font-weight: bold; padding: 10px;")
        header_layout.addWidget(self.title_label)
        header_layout.addStretch()
        self.content_layout.addLayout(header_layout)
        
        # 2. SAM Canvas
        self.image_display = QLabel("No Image Loaded")
        self.image_display.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_display.setStyleSheet("background-color: #000000; border: 1px solid #444; border-radius: 4px;")
        self.image_display.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.content_layout.addWidget(self.image_display, stretch=1)
        
        # 스타일 정의
        base_btn_style = "QPushButton { height: 34px; font-weight: bold; padding: 0 10px; }"
        toggle_btn_style = base_btn_style + """
            QPushButton:checked#set_btn { 
                background-color: #2ecc71; 
                color: white; 
                border: 1px solid #27ae60;
            }
            QPushButton:checked#pos_btn { background-color: #2196F3; color: white; }
            QPushButton:checked#neg_btn { background-color: #FF5252; color: white; }
        """

        # 3. Mode & Type Selection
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

        self.pos_btn.setVisible(False)
        self.neg_btn.setVisible(False)
        
        self.save_btn = QPushButton("💾 Save Pts")
        self.load_btn = QPushButton("📥 Load Pts")
        self.save_btn.setStyleSheet(base_btn_style)
        self.load_btn.setStyleSheet(base_btn_style)

        self.type_group = QButtonGroup(self)
        self.type_group.addButton(self.pos_btn)
        self.type_group.addButton(self.neg_btn)

        for btn in [self.set_btn, self.pos_btn, self.neg_btn, self.save_btn, self.load_btn]:
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            point_layout.addWidget(btn)
            
        self.content_layout.addWidget(point_group)
        
        # 4. Optimization Settings
        opt_group, opt_layout = self.create_group_box("", "horizontal")
        opt_layout.setContentsMargins(10, 0, 10, 0)
        opt_layout.setSpacing(15)
        
        # Maxiter Slider
        opt_layout.addWidget(QLabel(" Maxiter:"))
        self.thresh_slider = QSlider(Qt.Orientation.Horizontal)
        self.thresh_slider.setRange(10, 200) # 범위 현실화 (10~200회)
        self.thresh_slider.setValue(50)
        self.thresh_slider.setTickInterval(10)
        opt_layout.addWidget(self.thresh_slider, stretch=1) 
        
        self.thresh_label = QLabel("50")
        self.thresh_label.setFixedWidth(30)
        self.thresh_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        opt_layout.addWidget(self.thresh_label)

        # FTOL SpinBox
        opt_layout.addWidget(QLabel(" Tolerance:"))
        self.spin_ftol = QDoubleSpinBox()
        self.spin_ftol.setRange(1e-9, 1.0)
        self.spin_ftol.setDecimals(5)
        self.spin_ftol.setSingleStep(0.0001)
        self.spin_ftol.setValue(0.001)
        self.spin_ftol.setToolTip("Function Tolerance (종료 기준)")
        self.spin_ftol.setFixedWidth(100)
        opt_layout.addWidget(self.spin_ftol)
        
        self.content_layout.addWidget(opt_group)
        
        # 5. Action Buttons
        save_group, save_layout = self.create_group_box("", "horizontal")
        save_layout.setContentsMargins(10, 5, 10, 5)
        save_layout.setSpacing(8)
        
        self.check_btn = QPushButton("🔍 Check SAM")
        self.check_btn.setStyleSheet(base_btn_style)
        
        self.run_btn = QPushButton("🚀 Run Optimization")
        self.run_btn.setStyleSheet("QPushButton {background-color: #2E7D32; color: white; font-weight: bold; border-radius: 4px; height: 34px; padding: 0 10px; }")

        for btn in [self.check_btn, self.run_btn]:
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            save_layout.addWidget(btn)
            
        self.content_layout.addWidget(save_group)

        # 시그널 연결
        self.set_btn.toggled.connect(self.on_set_mode_toggled)
        self.pos_btn.clicked.connect(lambda: self.change_point_type("positive"))
        self.neg_btn.clicked.connect(lambda: self.change_point_type("negative"))
        self.run_btn.clicked.connect(self.on_run_optimization_clicked) # [수정] 핸들러 변경
        self.thresh_slider.valueChanged.connect(self.on_thresh_changed)

        self.save_btn.clicked.connect(self.save_points)
        self.load_btn.clicked.connect(self.load_points)
        self.check_btn.clicked.connect(lambda: self.check_sam.emit())

    # --- 최적화 실행 로직 ---
    def on_run_optimization_clicked(self):
        """
        [핵심] 최적화 버튼 클릭 시 실행되는 함수
        1. SAM 마스크를 기반으로 Feature Analysis 수행
        2. Visibility Optimizer 실행
        3. 결과 TF 적용
        """
        if not hasattr(self, 'last_analyzer_result') or self.last_analyzer_result is None:
            QMessageBox.warning(self, "Warning", "먼저 SAM을 실행하여 마스크를 생성해주세요 (Check SAM).")
            return

        try:
            self.emit_status("Running Optimization... Please wait.")
            
            # 1. 현재 TF 노드 가져오기
            current_nodes = self.last_analyzer_result.get('current_tf_nodes', [])
            
            # 2. 최적화 파라미터 가져오기 (UI)
            maxiter = self.thresh_slider.value()
            ftol = self.spin_ftol.value()
            
            # 3. Optimizer 초기화 및 실행
            optimizer = TFOptimizer(self.last_analyzer_result, current_nodes)
            
            # (옵션으로 maxiter 등을 전달할 수 있게 Optimizer 수정 가능)
            new_nodes = optimizer.optimize(ftol=ftol, maxiter=maxiter) 
            
            # 4. 결과 적용
            if new_nodes:
                self.tf_update_requested.emit(new_nodes) # Main Window -> TF Panel 업데이트
                QMessageBox.information(self, "Success", "TF Optimization Completed!")
                self.emit_status("Optimization Completed.")
            else:
                self.emit_status("Optimization Failed.")

        except Exception as e:
            print(f"Optimization Error: {e}")
            import traceback
            traceback.print_exc()
            QMessageBox.critical(self, "Error", f"Optimization failed: {e}")

    # --- 데이터 수신 (MainWindow에서 호출) ---
    def set_analyzer_result(self, result):
        """MainWindow에서 SAM 실행 후 분석된 데이터를 저장"""
        self.last_analyzer_result = result
        self.run_btn.setEnabled(True)
        print("✅ Analysis data received in OptimizationPanel.")

    # --- 기존 UI 핸들러들 ---
    def on_set_mode_toggled(self, checked):
        self.set_btn.setText("Set Mode: ON" if checked else "Enable Set Mode")
        self.pos_btn.setVisible(checked)
        self.neg_btn.setVisible(checked)
        self.pos_btn.setEnabled(checked)
        self.neg_btn.setEnabled(checked)
        self.set_mode_changed.emit(checked)

    def change_point_type(self, p_type):
        self.current_point_type = p_type
        self.pos_btn.setChecked(p_type == "positive")
        self.neg_btn.setChecked(p_type == "negative")
        self.point_type_changed.emit(p_type)

    def on_thresh_changed(self, value):
        self.thresh_label.setText(f"{value}")

    def save_points(self):
        if not self.picked_points:
            QMessageBox.warning(self, "Warning", "저장할 포인트가 없습니다.")
            return
        default_path = "./resources/Points"
        os.makedirs(default_path, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_file = os.path.join(default_path, f"points_{timestamp}.json")
        file_path, _ = QFileDialog.getSaveFileName(self, "Save Points", default_file, "JSON Files (*.json)")
        if file_path:
            with open(file_path, 'w') as f:
                json.dump(self.picked_points, f, indent=4)
            self.emit_status(f"Saved: {os.path.basename(file_path)}")

    def load_points(self):
        default_path = "./resources/Points"
        if not os.path.exists(default_path): os.makedirs(default_path, exist_ok=True)
        file_path, _ = QFileDialog.getOpenFileName(self, "Load Points", default_path, "JSON Files (*.json)")
        if file_path:
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)
                if isinstance(data, list):
                    self.picked_points = data
                    self.points_updated.emit(self.picked_points)
                    self.emit_status(f"Loaded {len(self.picked_points)} points.")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"로드 실패: {e}")

    def set_image_by_path(self, file_path):
        if os.path.exists(file_path):
            self.update_image(QImage(file_path))
        else:
            self.image_display.setText("File Not Found")

    def update_image(self, qimage):
        pixmap = QPixmap.fromImage(qimage)
        scaled_pixmap = pixmap.scaled(self.image_display.size(), 
                                    Qt.AspectRatioMode.KeepAspectRatio, 
                                    Qt.TransformationMode.SmoothTransformation)
        self.image_display.setPixmap(scaled_pixmap)

    def emit_status(self, msg):
        # BasePanel에는 statusbar 접근 권한이 없으므로 print로 대체하거나
        # MainWindow에서 연결된 시그널을 통해 처리해야 함.
        print(f"[OptPanel] {msg}")