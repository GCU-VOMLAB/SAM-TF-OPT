"""
간결화된 3D 렌더링 패널 - Standard 볼륨 렌더링 및 2D 포인트 오버레이 지원
OptimizationPanel과 동일한 레이아웃 구조 적용
버튼 기능 연결 완료
"""

from PyQt6.QtWidgets import (QVBoxLayout, QHBoxLayout, QLabel, QPushButton, 
                           QSlider, QRadioButton, QFrame, QMessageBox, QWidget, 
                           QSizePolicy, QStackedLayout) 
from PyQt6.QtCore import pyqtSignal, Qt, QPoint
from PyQt6.QtGui import QPainter, QColor, QPen
from src.gui.panel.base_panel import BasePanel
import sys



class PointOverlay(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        # 마우스 이벤트는 무시하고(아래 VTK로 전달), 배경은 투명하게
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        
        # ✅ [중요] Linux/Windows 호환성을 위한 네이티브 윈도우 속성 해제/설정
        # 복잡한 설정 다 빼고 기본 투명 위젯으로 동작하도록 합니다.
        
        self.setStyleSheet("background: transparent;")
        self.points = []
        self.show_overlay = False
        self.hide() # 초기엔 숨김

    def paintEvent(self, event):
        """그리기 로직"""
        if not self.show_overlay:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        painter.fillRect(self.rect(), QColor(0, 0, 0, 0))
        
        # 다시 그리기 모드를 정상으로 복구
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        
        # ✅ [수정] 복잡한 배경 지우기 로직 제거 
        # (WA_TranslucentBackground가 자동으로 처리함)
        
        if not self.points:
            return

        # 점 그리기
        for x, y, p_type in self.points:
            color = QColor(33, 150, 243, 255) if p_type == "positive" else QColor(244, 67, 54, 255)
            
            # 잘 보이게 외곽선(흰색) + 내부 색상
            painter.setPen(QPen(QColor(255, 255, 255, 255), 2))
            painter.setBrush(color)
            
            # 반지름 4 (지름 8) 크기의 원
            painter.drawEllipse(QPoint(int(x), int(y)), 4, 4)

    def clear_points(self):
        """화면의 모든 점 제거"""
        self.points = []
        self.update()
        
        # Ubuntu에서는 명시적으로 repaint
        if sys.platform.startswith('linux'):
            self.repaint()


class RenderingPanel(BasePanel):
    """간결화된 3D 렌더링 패널 - 2D Overlay 지원
    OptimizationPanel과 동일한 레이아웃 구조 적용
    """
    
    # 시그널 정의
    zoom_changed = pyqtSignal(float)
    camera_reset = pyqtSignal()
    sampling_rate_changed = pyqtSignal(float)
    rendering_saved = pyqtSignal(str)
    
    def __init__(self):
        try:
            from src.gui.widget.renderer_widget import VTKVolumeRenderer
            self.vtk_renderer = VTKVolumeRenderer()
        except Exception as e:
            print(f"❌ VTK 렌더러 생성 실패: {e}")
            self.vtk_renderer = None
            
        super().__init__("3D Volume Rendering", collapsible=False)
        
    def cleanup(self):
        """패널 정리 - VTK 리소스 해제"""
        if hasattr(self, 'vtk_renderer') and self.vtk_renderer:
            self.vtk_renderer.cleanup()

    def setup_content(self):
        """내용 설정 및 2D 오버레이 레이어 구성
        OptimizationPanel과 동일한 구조로 맞춤
        """
        # 1. 헤더 영역 (OptimizationPanel과 동일)
        header_layout = QHBoxLayout()
        self.title_label = QLabel("🎮 3D Volume Rendering")
        self.title_label.setStyleSheet("font-size: 18px; font-weight: bold; padding: 10px;")
        header_layout.addWidget(self.title_label)
        header_layout.addStretch()
        self.content_layout.addLayout(header_layout)
        
        # 2. VTK 렌더링 위젯 및 오버레이 (중첩 배치)
        if self.vtk_renderer:
            self.render_container = QWidget()
            
            # ✅ [핵심] QStackedLayout 사용: 위젯을 종이처럼 겹쳐서 배치
            # StackAll 모드: 겹쳐진 모든 위젯을 동시에 보여줌 (투명도 지원)
            self.stack_layout = QStackedLayout(self.render_container)
            self.stack_layout.setStackingMode(QStackedLayout.StackingMode.StackAll)
            self.stack_layout.setContentsMargins(0, 0, 0, 0)
            
            # (Layer 0) 바닥: VTK 렌더러
            self.stack_layout.addWidget(self.vtk_renderer)
            
            # (Layer 1) 위: 오버레이 (자동으로 맨 위에 올라감)
            self.overlay = PointOverlay()
            self.overlay.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            self.stack_layout.addWidget(self.overlay)
            
            # 컨테이너 스타일 및 배치
            self.render_container.setStyleSheet("background-color: #000000; border: 1px solid #444;")
            self.render_container.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            
            self.content_layout.addWidget(self.render_container, stretch=1)
        
        # --- 3 & 4. 카메라 및 줌 컨트롤 ---
        camera_group, camera_layout = self.create_group_box("", "horizontal")
        camera_layout.setSpacing(8)
        camera_layout.setContentsMargins(10, 5, 10, 5)

        btn_style = "QPushButton { height: 32px; padding: 0 5px; font-weight: bold; }"
        
        self.zoom_in_btn = QPushButton("Zoom In")
        self.zoom_in_btn.setFixedWidth(80)
        self.zoom_in_btn.setStyleSheet(btn_style)
        self.zoom_in_btn.clicked.connect(self.zoom_in)
        
        self.zoom_out_btn = QPushButton("Zoom Out")
        self.zoom_out_btn.setFixedWidth(80)
        self.zoom_out_btn.setStyleSheet(btn_style)
        self.zoom_out_btn.clicked.connect(self.zoom_out)
        
        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setFixedWidth(60)
        self.reset_btn.setStyleSheet(btn_style)
        self.reset_btn.clicked.connect(self.reset_view)

        camera_layout.addWidget(self.zoom_in_btn)
        camera_layout.addWidget(self.zoom_out_btn)
        camera_layout.addWidget(self.reset_btn)

        # 구분선
        line1 = QFrame()
        line1.setFrameShape(QFrame.Shape.VLine)
        line1.setStyleSheet("background-color: #444;")
        camera_layout.addWidget(line1)

        camera_layout.addWidget(QLabel("🔍 Zoom:"))
        self.zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.zoom_slider.setRange(10, 150)
        self.zoom_slider.setValue(100)
        self.zoom_slider.valueChanged.connect(self.on_zoom_slider_changed)
        camera_layout.addWidget(self.zoom_slider, stretch=1) 
        
        self.zoom_label = QLabel("1.0x")
        self.zoom_label.setFixedWidth(40)
        camera_layout.addWidget(self.zoom_label)

        self.content_layout.addWidget(camera_group)
        
        # --- 5. 렌더링 품질 컨트롤 ---
        quality_group, quality_layout = self.create_group_box("", "horizontal")
        quality_layout.setContentsMargins(10, 5, 10, 5)
        quality_layout.addWidget(QLabel("🔬 Sampling Rate:"))
        
        self.sampling_rate_slider = QSlider(Qt.Orientation.Horizontal)
        self.sampling_rate_slider.setRange(1, 1000)
        self.sampling_rate_slider.setValue(50)
        self.sampling_rate_slider.valueChanged.connect(self.on_sampling_rate_changed)
        quality_layout.addWidget(self.sampling_rate_slider, stretch=1)
        
        self.sampling_rate_label = QLabel("0.50x")
        self.sampling_rate_label.setFixedWidth(45)
        quality_layout.addWidget(self.sampling_rate_label)
        
        self.content_layout.addWidget(quality_group)
        
        # --- 6. 렌더링 저장 컨트롤 ---
        save_group, save_layout = self.create_group_box("", "horizontal")
        save_layout.setContentsMargins(10, 5, 10, 5)
        
        self.save_current_size_radio = QRadioButton("Current")
        self.save_current_size_radio.setChecked(True)
        save_layout.addWidget(self.save_current_size_radio)
        
        self.save_square_radio = QRadioButton("1:1")
        save_layout.addWidget(self.save_square_radio)

        save_btn_style = "QPushButton { height: 35px; padding: 0 10px; }"
        
        save_render_btn = QPushButton("📸 Save Image")
        save_render_btn.setStyleSheet(save_btn_style)
        save_render_btn.clicked.connect(self.save_current_rendering)
        save_layout.addWidget(save_render_btn)
        
        save_cam_btn = QPushButton("💾 Save Cam")
        save_cam_btn.setStyleSheet(save_btn_style)
        save_cam_btn.clicked.connect(self.save_current_camera_to_file)
        save_layout.addWidget(save_cam_btn)
        
        load_cam_btn = QPushButton("📥 Load Cam")
        load_cam_btn.setStyleSheet(save_btn_style)
        load_cam_btn.clicked.connect(self.load_camera_from_file)
        save_layout.addWidget(load_cam_btn)
        
        self.content_layout.addWidget(save_group)
        
        # VTK 렌더러 콜백 설정
        if self.vtk_renderer:
            self.vtk_renderer.update_zoom_callback = self.update_zoom_slider_from_camera

    # --- 오버레이 제어 메서드 ---

    # def resizeEvent(self, event):
    #     """패널 크기 변경 시 오버레이 크기도 동기화"""
    #     super().resizeEvent(event)
    #     self.update_overlay_geometry()

    def add_point_2d(self, x, y, p_type):
        """2D 오버레이에 점 추가"""
        if hasattr(self, 'overlay'):
            self.overlay.points.append((x, y, p_type))
            # 데이터 변경 후 다시 그리기 요청
            self.overlay.update()

    def set_overlay_visible(self, visible):
        """오버레이 활성화 및 초기화"""
        if hasattr(self, 'overlay'):
            self.overlay.show_overlay = visible
            if visible:
                self.overlay.show()
                # 스택 레이아웃에서 맨 위로 명시적 이동 (안전장치)
                self.stack_layout.setCurrentWidget(self.overlay)
            else:
                self.overlay.clear_points() # 기존 메서드가 없다면 points = [] 로 대체
                self.overlay.hide()

    # def update_overlay_geometry(self):
    #     """오버레이 크기 동기화 - HiDPI 고려"""
    #     if hasattr(self, 'overlay') and self.vtk_renderer:
    #         # vtk_widget의 크기를 그대로 사용
    #         width = self.vtk_renderer.vtk_widget.width()
    #         height = self.vtk_renderer.vtk_widget.height()
            
    #         # HiDPI 디스플레이에서는 물리적 크기 사용
    #         if sys.platform.startswith('linux'):
    #             device_pixel_ratio = self.vtk_renderer.vtk_widget.devicePixelRatioF()
    #             if device_pixel_ratio > 1.0:
    #                 width = int(width / device_pixel_ratio)
    #                 height = int(height / device_pixel_ratio)
            
    #         self.overlay.setGeometry(0, 0, width, height)
    #         print(f"[DEBUG] Overlay geometry updated: {width}x{height}")

    # --- 데이터 및 렌더링 설정 메서드 ---

    def set_volume_data(self, volume_data):
        """볼륨 데이터 설정"""
        if self.vtk_renderer:
            self.vtk_renderer.set_volume_data(volume_data)

    def update_transfer_function(self, tf_array):
        """Transfer Function 업데이트"""
        if self.vtk_renderer:
            self.vtk_renderer.update_transfer_function_optimized(tf_array)
    
    def set_background_color(self, color1, color2=None):
        """배경색 설정"""
        if self.vtk_renderer:
            self.vtk_renderer.set_background_color(color1, color2)
    
    def set_shading(self, enabled):
        """쉐이딩 설정"""
        if self.vtk_renderer:
            self.vtk_renderer.set_shading(enabled)
    
    def set_lighting_property(self, property_type, value):
        """조명 속성 설정"""
        if self.vtk_renderer:
            if property_type == "ambient":
                self.vtk_renderer.set_ambient(value)
            elif property_type == "diffuse":
                self.vtk_renderer.set_diffuse(value)
            elif property_type == "specular":
                self.vtk_renderer.set_specular(value)
    
    # --- 카메라 조작 메서드 ---

    def zoom_in(self):
        current_value = self.zoom_slider.value()
        self.zoom_slider.setValue(min(150, current_value + 20))
    
    def zoom_out(self):
        current_value = self.zoom_slider.value()
        self.zoom_slider.setValue(max(10, current_value - 20))
    
    def reset_view(self):
        if self.vtk_renderer:
            self.vtk_renderer.reset_camera_manual()
            self.zoom_slider.setValue(100)
            self.zoom_label.setText("1.0x")
            self.camera_reset.emit()
    
    def on_zoom_slider_changed(self, value):
        if self.vtk_renderer:
            zoom_factor = value / 100.0
            if self.vtk_renderer.set_zoom_factor(zoom_factor):
                self.zoom_label.setText(f"{zoom_factor:.1f}x")
                self.zoom_changed.emit(zoom_factor)
    
    def update_zoom_slider_from_camera(self):
        if self.vtk_renderer:
            zoom_factor = self.vtk_renderer.get_current_zoom_factor()
            slider_value = int(zoom_factor * 100)
            slider_value = max(10, min(150, slider_value))
            
            self.zoom_slider.blockSignals(True)
            self.zoom_slider.setValue(slider_value)
            self.zoom_slider.blockSignals(False)
            
            self.zoom_label.setText(f"{zoom_factor:.1f}x")
    
    def on_sampling_rate_changed(self, value):
        rate = value / 100.0
        self.sampling_rate_label.setText(f"{rate:.2f}x")
        
        if self.vtk_renderer:
            self.vtk_renderer.set_ray_sampling_rate(rate)
        
        self.sampling_rate_changed.emit(rate)
    
    # --- 파일 입출력 및 저장 메서드 ---

    def save_current_rendering(self):
        if not self.vtk_renderer:
            QMessageBox.critical(self, "Error", "VTK 렌더러가 초기화되지 않았습니다.")
            return
        
        use_square = self.save_square_radio.isChecked()
        filename = self.vtk_renderer.save_current_rendering(use_square_ratio=use_square)
        
        if filename:
            import os
            ratio_info = "1:1 ratio" if use_square else "current size"
            self.emit_status(f"Rendering saved ({ratio_info}): {os.path.basename(filename)}")
            QMessageBox.information(self, "Rendering Saved", f"Rendering saved:\n{filename}")
            self.rendering_saved.emit(filename)
        else:
            QMessageBox.critical(self, "Error", "Failed to save rendering")

    def apply_clipping(self, axis, min_val, max_val):
        """클리핑 적용"""
        if hasattr(self, 'vtk_renderer') and self.vtk_renderer:
            if hasattr(self.vtk_renderer.clipping_manager, 'get_current_volume'):
                volume = self.vtk_renderer.clipping_manager.get_current_volume()
                if volume and volume.GetMapper() and volume.GetMapper().GetInput():
                    bounds = volume.GetMapper().GetInput().GetBounds()
                    
                    axis_map = {'x': 0, 'y': 1, 'z': 2}
                    if axis in axis_map:
                        axis_index = axis_map[axis]
                        
                        if axis_index == 0:
                            axis_min, axis_max = bounds[0], bounds[1]
                        elif axis_index == 1:
                            axis_min, axis_max = bounds[2], bounds[3]
                        else:
                            axis_min, axis_max = bounds[4], bounds[5]
                        
                        min_pos = axis_min + min_val * (axis_max - axis_min)
                        max_pos = axis_min + max_val * (axis_max - axis_min)
                        
                        self.vtk_renderer.set_clipping_range(axis_index, min_pos, max_pos)
    
    def set_clipping_enabled(self, enabled):
        """클리핑 활성화/비활성화"""
        if hasattr(self, 'vtk_renderer') and self.vtk_renderer:
            self.vtk_renderer.enable_clipping(enabled)
            if not enabled:
                self.vtk_renderer.reset_clipping()
            else:
                self.apply_clipping('x', 0.0, 1.0)
                self.apply_clipping('y', 0.0, 1.0)
                self.apply_clipping('z', 0.0, 1.0)

    def save_current_camera_to_file(self):
        """현재 카메라 상태를 JSON 파일로 저장"""
        from PyQt6.QtWidgets import QFileDialog
        import json
        from datetime import datetime
        
        camera_info = self.get_camera_info()
        if not camera_info:
            QMessageBox.warning(self, "Warning", "카메라 정보를 가져올 수 없습니다.")
            return
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Camera State", 
            f"./resources/Camera/camera_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            "JSON Files (*.json);;All Files (*)"
        )
        
        if file_path:
            if not file_path.lower().endswith('.json'):
                file_path += '.json'
            
            try:
                camera_data = {
                    'camera_state': {
                        'position': list(camera_info['position']),
                        'focal_point': list(camera_info['focal_point']),
                        'view_up': list(camera_info['view_up']),
                        'view_angle': camera_info['view_angle'],
                        'distance': camera_info.get('distance', 0)
                    },
                    'zoom_factor': self.zoom_slider.value() / 100.0,
                    'timestamp': datetime.now().isoformat(),
                    'version': '3.0'
                }
                
                with open(file_path, 'w') as f:
                    json.dump(camera_data, f, indent=2)
                
                self.emit_status(f"Camera state saved: {file_path}")
                QMessageBox.information(self, "Save Complete", f"Camera state saved!\n{file_path}")
                
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to save camera state:\n{str(e)}")

    def load_camera_from_file(self):
        """JSON 파일에서 카메라 상태 로드"""
        from PyQt6.QtWidgets import QFileDialog
        import json
        
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Load Camera State", "./resources/Camera",
            "JSON Files (*.json);;All Files (*)"
        )
        
        if file_path:
            try:
                with open(file_path, 'r') as f:
                    camera_data = json.load(f)
                
                if 'camera_state' in camera_data:
                    camera_state = camera_data['camera_state']
                    
                    camera_info = {
                        'position': tuple(camera_state['position']),
                        'focal_point': tuple(camera_state['focal_point']),
                        'view_up': tuple(camera_state['view_up']),
                        'view_angle': camera_state['view_angle'],
                        'distance': camera_state.get('distance', 0)
                    }
                    
                    if self.set_camera_info(camera_info):
                        if 'zoom_factor' in camera_data:
                            zoom_value = int(camera_data['zoom_factor'] * 100)
                            self.zoom_slider.setValue(zoom_value)
                        
                        self.emit_status(f"Camera state loaded")
                        QMessageBox.information(self, "Load Complete", "Camera state loaded!")
                    else:
                        QMessageBox.warning(self, "Warning", "Failed to apply camera state")
                else:
                    QMessageBox.warning(self, "Warning", "Invalid camera state file format")
                    
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load camera state:\n{str(e)}")

    def get_camera_info(self):
        """카메라 정보 반환"""
        if self.vtk_renderer and hasattr(self.vtk_renderer, 'renderer'):
            renderer = self.vtk_renderer.renderer
            if renderer:
                camera = renderer.GetActiveCamera()
                if camera:
                    return {
                        'position': camera.GetPosition(),
                        'focal_point': camera.GetFocalPoint(),
                        'view_up': camera.GetViewUp(),
                        'view_angle': camera.GetViewAngle(),
                        'distance': camera.GetDistance()
                    }
        return None
    
    def set_camera_info(self, camera_info):
        """카메라 정보 설정"""
        if (self.vtk_renderer and hasattr(self.vtk_renderer, 'renderer') and 
            self.vtk_renderer.renderer and camera_info):
            camera = self.vtk_renderer.renderer.GetActiveCamera()
            if camera:
                try:
                    camera.SetPosition(camera_info['position'])
                    camera.SetFocalPoint(camera_info['focal_point'])
                    camera.SetViewUp(camera_info['view_up'])
                    camera.SetViewAngle(camera_info['view_angle'])
                    
                    if hasattr(self.vtk_renderer, 'vtk_widget'):
                        self.vtk_renderer.vtk_widget.GetRenderWindow().Render()
                    return True
                except Exception as e:
                    print(f"❌ 카메라 설정 실패: {e}")
        return False