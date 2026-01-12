import sys
import os

# VTK 환경 설정
os.environ['LIBGL_ALWAYS_SOFTWARE'] = '1'
os.environ['MESA_GL_VERSION_OVERRIDE'] = '3.2'
os.environ['VTK_USE_OSMESA'] = '1'

import numpy as np
from PyQt6.QtWidgets import *
from PyQt6.QtCore import *
from PyQt6.QtGui import *

# 패널 임포트
from src.gui.panel.file_panel import FilePanel
from src.gui.panel.tf_panel import TransferFunctionPanel
from src.gui.panel.rendering_panel import RenderingPanel
from src.gui.panel.optimization_panel import OptimizationPanel
from src.core.support_sam import SAMService

class VolumeRenderingMainWindow(QMainWindow):
    """간결화된 메인 윈도우 - Standard 렌더링 및 SAM 최적화 지원"""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Volume Rendering & Optimization Tool")
        self.setGeometry(100, 100, 1600, 900)
        self.setMinimumSize(1600, 900)
        self.setMaximumSize(1600, 900)
        
        self.volume_data = None
        self.voxel_spacing = (1.0, 1.0, 1.0)
        
        self.sam_model = SAMService()
        self.sam_model.loaded.connect(lambda: print("SAM loaded"))
        self.sam_model.predicted.connect(self.on_mask)
        self.sam_model.error.connect(self.on_sam_error)
        self.sam_model.load_async()

        self.init_ui()
        self.create_panels()
        self.connect_signals()
        
        self.statusBar().showMessage("Ready - Load volume data to start")
        self.tf_panel.reset_background_color()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QHBoxLayout(central_widget)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(5, 5, 5, 5)

        # 1. 왼쪽 패널
        left_container = QWidget()
        left_container.setFixedWidth(450)
        left_container.setStyleSheet("background-color: #2d2d2d;")
        
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setStyleSheet("QScrollArea { border: none; background-color: #2d2d2d; }")
        
        scroll_content = QWidget()
        self.left_layout = QVBoxLayout(scroll_content)
        self.left_layout.setContentsMargins(0, 0, 0, 0)
        scroll_area.setWidget(scroll_content)
        
        left_main_layout = QVBoxLayout(left_container)
        left_main_layout.addWidget(scroll_area)
        main_layout.addWidget(left_container)

        # 2. 중앙 렌더링 영역
        self.center_widget = QWidget()
        self.center_layout = QVBoxLayout(self.center_widget)
        self.center_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(self.center_widget, stretch=1)

        # 3. 오른쪽 최적화 패널 영역
        self.right_container = QWidget()
        self.right_layout = QVBoxLayout(self.right_container)
        self.right_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(self.right_container, stretch=1)

    def create_panels(self):
        self.file_panel = FilePanel()
        self.left_layout.addWidget(self.file_panel)

        self.tf_panel = TransferFunctionPanel()
        self.left_layout.addWidget(self.tf_panel)
        self.left_layout.addStretch(1)

        self.rendering_panel = RenderingPanel()
        self.center_layout.addWidget(self.rendering_panel)
        
        self.optimization_panel = OptimizationPanel()
        self.right_layout.addWidget(self.optimization_panel)
        
        self.tf_panel.rendering_panel = self.rendering_panel

    def connect_signals(self):
        self.file_panel.volume_loaded.connect(self.on_volume_loaded)
        self.tf_panel.tf_changed.connect(self.on_tf_changed)
        self.tf_panel.background_color_changed.connect(self.on_background_color_changed)
        self.tf_panel.shading_changed.connect(self.on_shading_changed)
        self.tf_panel.lighting_changed.connect(self.on_lighting_changed)
        self.tf_panel.light_direction_changed.connect(self.on_light_direction_changed)
        self.tf_panel.follow_camera_changed.connect(self.on_follow_camera_changed)
        self.tf_panel.ambient_color_changed.connect(self.on_ambient_color_changed)
        self.tf_panel.diffuse_color_changed.connect(self.on_diffuse_color_changed)
        self.tf_panel.specular_color_changed.connect(self.on_specular_color_changed)
        self.tf_panel.clipping_changed.connect(self.on_clipping_changed)
        self.tf_panel.clipping_enabled_changed.connect(self.on_clipping_enabled_changed)

        # Optimization Panel 시그널
        self.optimization_panel.set_mode_changed.connect(self.on_set_mode_changed)
        self.optimization_panel.point_type_changed.connect(self.on_point_type_changed)
        self.optimization_panel.check_sam.connect(self.on_check_sam)
        
        # 렌더러의 2D 피킹 시그널 연결
        if hasattr(self.rendering_panel.vtk_renderer, 'point_2d_picked'):
            self.rendering_panel.vtk_renderer.point_2d_picked.connect(self.on_point_2d_picked)

    def on_set_mode_changed(self, enabled):
        """Set 모드 변경 시 데이터 및 화면 강제 초기화"""
        
        # 1. 데이터 초기화
        self.optimization_panel.picked_points = []
        self.optimization_panel.points_updated.emit([])

        # 2. VTK 오버레이 초기화
        if self.rendering_panel.vtk_renderer:
            self.rendering_panel.vtk_renderer.clear_overlay_points()
            self.rendering_panel.set_overlay_visible(enabled)

        # 3. VTK 상호작용 설정
        if self.rendering_panel.vtk_renderer:
            self.rendering_panel.vtk_renderer.set_interaction_enabled(not enabled)
            self.rendering_panel.vtk_renderer.set_picking_enabled(enabled)
        
        status = "SET MODE: ON (Pick Points)" if enabled else "SET MODE: OFF (Navigation)"
        self.statusBar().showMessage(status)

    def on_point_type_changed(self, p_type):
        if self.rendering_panel.vtk_renderer:
            self.rendering_panel.vtk_renderer.current_pick_type = p_type

    def on_point_2d_picked(self, vtk_x, vtk_y):
        """점이 찍혔을 때 - VTK 좌표 그대로 사용"""
        p_type = self.optimization_panel.current_point_type
        
        # 데이터 저장 (VTK 좌표)
        self.optimization_panel.picked_points.append({'pos': (vtk_x, vtk_y), 'type': p_type})
        
        # VTK 오버레이에 점 추가 (VTK 좌표 그대로)
        self.rendering_panel.add_point_2d(vtk_x, vtk_y, p_type)

    def on_check_sam(self):
        """SAM Check 버튼 클릭 시 실행"""

        points_data = self.optimization_panel.picked_points
        if not points_data:
            QMessageBox.warning(self, "Warning", "선택된 포인트가 없습니다. Set Mode에서 포인트를 먼저 찍어주세요.")
            return

        self.statusBar().showMessage("Capturing Scene & Running SAM... Please wait.")
        QApplication.processEvents()  # UI 갱신

        # 1. 현재 화면 캡처
        image_path = self.rendering_panel.save_current_rendering(return_filename=True)
        if not image_path:
            self.statusBar().showMessage("Error: Failed to capture screenshot.")
            return

        # 2. 이미지 높이 구하기 (좌표 변환용)
        # 이미지 파일에서 읽거나 렌더러에서 가져옴
        from PIL import Image
        pil_img = Image.open(image_path)
        img_width, img_height = pil_img.size

        print(f"Captured Image Size: {img_width} x {img_height}")

        

    # --- SAM 관련 핸들러들 ---
    def on_mask(self, mask):
        if mask is None:
            print("No mask")
            return
        print("Got mask:", mask.shape)

    def on_sam_error(self, msg):
        print("SAM error:", msg)

    def closeEvent(self, e):
        self.sam.shutdown()
        super().closeEvent(e)


    # --- 볼륨 핸들러들 ---
    def on_volume_loaded(self, volume_data):
        self.volume_data = volume_data
        self.voxel_spacing = self.file_panel.voxel_spacing
        self.rendering_panel.vtk_renderer.voxel_spacing = self.voxel_spacing
        self.rendering_panel.set_volume_data(volume_data)
        self.tf_panel.set_volume_data(volume_data)
        self.tf_panel.reset_clipping_safe()

    def on_tf_changed(self, tf_array):
        self.rendering_panel.update_transfer_function(tf_array)
    
    def on_background_color_changed(self, color1, color2):
        self.rendering_panel.set_background_color(color1, color2)
    
    def on_shading_changed(self, enabled):
        self.rendering_panel.set_shading(enabled)
    
    def on_lighting_changed(self, property_type, value):
        self.rendering_panel.set_lighting_property(property_type, value)

    def on_light_direction_changed(self, x, y, z):
        if self.rendering_panel.vtk_renderer:
            self.rendering_panel.vtk_renderer.set_light_position('key', x, y, z)

    def on_follow_camera_changed(self, enabled):
        self.rendering_panel.vtk_renderer.set_follow_camera(enabled)

    def on_ambient_color_changed(self, r, g, b):
        self.rendering_panel.vtk_renderer.set_ambient_color(r, g, b)

    def on_diffuse_color_changed(self, r, g, b):
        self.rendering_panel.vtk_renderer.set_diffuse_color(r, g, b)

    def on_specular_color_changed(self, r, g, b):
        self.rendering_panel.vtk_renderer.set_specular_color(r, g, b)
        
    def on_clipping_changed(self, axis, min_val, max_val):
        self.rendering_panel.apply_clipping(axis, min_val, max_val)
    
    def on_clipping_enabled_changed(self, enabled):
        self.rendering_panel.set_clipping_enabled(enabled)

    def closeEvent(self, event):
        if hasattr(self, 'rendering_panel'):
            self.rendering_panel.cleanup()
        super().closeEvent(event)