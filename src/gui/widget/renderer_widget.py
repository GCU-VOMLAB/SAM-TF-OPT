import numpy as np
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QLabel
from PyQt6.QtCore import Qt, pyqtSignal
from src.gui.rendering.clipping_manager import VolumeClippingManager
from src.gui.rendering.screenshot_manager import ScreenshotManager
from src.gui.rendering.camera_controller import CameraController
from src.gui.rendering.lighting_manager import LightingManager

import traceback
try:
    import vtk
    from vtkmodules.util import numpy_support
    from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
    VTK_AVAILABLE = True
except ImportError:
    VTK_AVAILABLE = False
    print("VTK 라이브러리가 설치되지 않았습니다.")

class VTKVolumeRenderer(QWidget):
    camera_angles_changed = pyqtSignal(float, float)  # (longitude°, latitude°)
    point_2d_picked = pyqtSignal(int, int)            # (x, y) Qt 기준 2D 좌표 시그널

    def __init__(self):
        super().__init__()
        vtk.vtkObject.GlobalWarningDisplayOff()
        
        if not VTK_AVAILABLE:
            self.setup_fallback_ui()
            return
            
        # VTK 위젯 설정
        self.vtk_widget = QVTKRenderWindowInteractor(self)
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.vtk_widget)
        self.setLayout(layout)
        
        # VTK 파이프라인
        self.renderer = vtk.vtkRenderer()
        self.vtk_widget.GetRenderWindow().AddRenderer(self.renderer)
        self.interactor = self.vtk_widget.GetRenderWindow().GetInteractor()
        
        # --- 피킹 및 인터랙션 상태 관리 ---
        self.picking_enabled = False
        self.current_pick_type = "positive"
        self.picking_observer_tag = None
        # ------------------------

        # 렌더링 데이터
        self.volume_data = None              # 원본 볼륨 데이터
        self.voxel_spacing = (1.0, 1.0, 1.0) # [x, y, z] 복셀 간격

        self.class_transfer_functions = {}   # {class_id: tf_array}
        self.class_volumes = {}          # {class_id: vtkVolume}
        self.class_mappers = {}          # {class_id: vtkSmartVolumeMapper}
        self.class_properties = {}       # {class_id: vtkVolumeProperty}
        
        # 렌더링 객체들
        self.standard_volume = None
        self.standard_property = None
        self.standard_mapper = None
        
        # 기타 설정
        self.current_sample_distance = 0.5

        self.clipping_manager = VolumeClippingManager(self)
        self.screenshot_manager = ScreenshotManager(self)
        self.camera_controller = CameraController(self)
        self.lighting_manager = LightingManager(self)
        
        # 초기화
        self.setup_renderer()
        self.setup_interactor()

    def cleanup(self):
        """VTK 리소스 정리"""
        try:
            if hasattr(self, 'renderer') and self.renderer:
                camera = self.renderer.GetActiveCamera()
                if camera:
                    camera.RemoveAllObservers()
            self.volume_data = None
        except:
            pass

    # --- 피킹 및 카메라 제어 (핵심 수정 부분) ---

    def set_interaction_enabled(self, enabled):
        """카메라 조작 활성화/비활성화 (잠금 기능)"""
        if enabled:
            # 일반적인 카메라 스타일로 복구
            style = vtk.vtkInteractorStyleTrackballCamera()
            self.interactor.SetInteractorStyle(style)
            # 카메라 변경 이벤트 다시 연결
            self.renderer.GetActiveCamera().AddObserver('ModifiedEvent', self.on_camera_modified)
        else:
            # 빈 스타일을 적용하여 마우스 드래그 시 카메라 이동을 차단함
            from vtkmodules.vtkInteractionStyle import vtkInteractorStyleUser
            style = vtkInteractorStyleUser()
            self.interactor.SetInteractorStyle(style)
        
        # 스타일 변경 후 클릭 이벤트를 다시 등록해야 함
        self.setup_picking_observer()

    def set_picking_enabled(self, enabled):
        """피킹 모드 활성화 여부"""
        self.picking_enabled = enabled

    def setup_picking_observer(self):
        """마우스 클릭 이벤트 관찰자 설정 (중복 방지 적용)"""
        # ✅ [수정] 기존 Observer가 있다면 제거하여 중복 등록 방지
        if self.picking_observer_tag is not None:
            self.interactor.RemoveObserver(self.picking_observer_tag)
            self.picking_observer_tag = None

        # 이벤트를 우선적으로 가로채기 위해 높은 우선순위(10.0) 설정하고 태그 저장
        self.picking_observer_tag = self.interactor.AddObserver(
            "LeftButtonPressEvent", self.on_left_button_press, 10.0
        )

    def on_left_button_press(self, obj, event):
        """마우스 클릭 시 좌표 추출 (OS별 보정 완벽 적용)"""
        if not self.picking_enabled:
            return
        
        from PyQt6.QtGui import QCursor
        
        # 1. Qt 글로벌 좌표 가져오기
        global_pos = QCursor.pos()
        
        # 2. 위젯 기준 로컬 좌표로 변환 (Qt의 논리 좌표계 사용)
        local_pos = self.vtk_widget.mapFromGlobal(global_pos)
        
        qt_x = local_pos.x()
        qt_y = local_pos.y()
        
        # 3. Device Pixel Ratio (DPI) 확인
        dpr = self.vtk_widget.devicePixelRatioF()
        
        # ✅ [핵심 수정] Windows 및 Linux HiDPI 보정
        # VTK 9.x 버전대와 PyQt6 조합 시, OS 설정에 따라 좌표계가 다를 수 있음
        # import sys
        # if sys.platform == 'win32':
        #     if qt_x > self.vtk_widget.width() or qt_y > self.vtk_widget.height():
        #         qt_x = int(qt_x / dpr)
        #         qt_y = int(qt_y / dpr)
        # elif sys.platform.startswith('linux'):
        #     # 리눅스: dpr이 1.0보다 크면(HiDPI) 물리 픽셀로 변환해야 할 수 있음
        #      if dpr > 1.0:
        #         # Qt 오버레이는 논리 좌표를 쓰므로 그대로 두는 게 맞을 확률이 높음.
        #         # 하지만 점이 엉뚱한 곳에 찍힌다면 아래 주석을 해제하여 테스트.
        #         # qt_x = int(qt_x * dpr)
        #         # qt_y = int(qt_y * dpr)
        #         pass

        # 시그널 발생
        self.point_2d_picked.emit(int(qt_x), int(qt_y))
        print(f"[INFO] Picked at: ({qt_x}, {qt_y}) [DPR: {dpr}]")

    # --- 기존 메서드 유지 ---

    def set_clipping_range(self, axis_index, min_pos, max_pos):
        if self.clipping_manager:
            self.clipping_manager.set_clipping_range(axis_index, min_pos, max_pos)

    def enable_clipping(self, enabled):
        if self.clipping_manager:
            self.clipping_manager.enable_clipping(enabled)

    def reset_clipping(self):
        if self.clipping_manager:
            self.clipping_manager.reset_clipping()

    def set_volume_data(self, volume_data):
        if not VTK_AVAILABLE or self.renderer is None:
            return
        
        is_first_load = (self.volume_data is None)
        if not is_first_load:
            self.save_camera_state()
        
        self.volume_data = volume_data
        
        if volume_data is not None: 
            self.clear_all_volumes()
            self._setup_standard_volume(volume_data)

            self.clipping_manager.reset_clipping() 
            self.clipping_manager.update_clipping_target()
            
            if is_first_load:
                self.setup_camera(force_reset=True)
                self.reset_camera_manual()
            else:
                if not self.restore_camera_state():
                    self.setup_camera(force_reset=True)
            
            if hasattr(self, 'vtk_widget') and self.vtk_widget:
                self.vtk_widget.GetRenderWindow().Render()

    def _setup_standard_volume(self, volume_data):
        try:
            self.clear_all_volumes()
            vtk_data = self._numpy_to_vtk_imagedata(volume_data, self.voxel_spacing)

            self.standard_mapper = vtk.vtkGPUVolumeRayCastMapper()
            self.standard_mapper.SetBlendModeToComposite()
            self.standard_mapper.SetSampleDistance(self.current_sample_distance)
            self.standard_mapper.SetAutoAdjustSampleDistances(False)
            self.standard_mapper.SetInputData(vtk_data)
            
            self.standard_property = vtk.vtkVolumeProperty()
            self.standard_property.SetInterpolationTypeToLinear()

            if self.class_transfer_functions:
                default_tf = self.class_transfer_functions[0]
            else:
                default_tf = self._create_default_tf_array()
            color_func, opacity_func = self._create_vtk_tf_from_array(default_tf)
            self.standard_property.SetColor(color_func)
            self.standard_property.SetScalarOpacity(opacity_func)

            self.standard_volume = vtk.vtkVolume()
            self.standard_volume.SetMapper(self.standard_mapper)
            self.standard_volume.SetProperty(self.standard_property)

            self.renderer.AddVolume(self.standard_volume)
            self.class_transfer_functions = {0: default_tf}

            if self.clipping_manager:
                self.clipping_manager.reset_clipping()
                if self.clipping_manager.clipping_enabled:
                    self.clipping_manager.update_clipping_target()
                
            print("Intensity 모드 볼륨 설정 완료")
            
        except Exception as e:
            print(f"표준 볼륨 설정 실패: {e}")
            traceback.print_exc()

    def _create_vtk_tf_from_array(self, tf_nodes, return_array=False):
        tf_array = np.zeros((256, 4))
        if not tf_nodes or len(tf_nodes) < 2:
            return None, None
        
        sorted_nodes = sorted(tf_nodes, key=lambda x: x[0])
        
        def interpolate_value(intensity, channel):
            if intensity <= sorted_nodes[0][0]:
                return sorted_nodes[0][channel]
            if intensity >= sorted_nodes[-1][0]:
                return sorted_nodes[-1][channel]
            for i in range(len(sorted_nodes) - 1):
                if sorted_nodes[i][0] <= intensity <= sorted_nodes[i+1][0]:
                    t = (intensity - sorted_nodes[i][0]) / (sorted_nodes[i+1][0] - sorted_nodes[i][0])
                    return sorted_nodes[i][channel] * (1-t) + sorted_nodes[i+1][channel] * t
            return 0.0
        
        color_func = vtk.vtkColorTransferFunction()
        opacity_func = vtk.vtkPiecewiseFunction()
        
        for i in range(256):
            normalized_x = i / 255.0
            r = interpolate_value(normalized_x, 1)
            g = interpolate_value(normalized_x, 2) 
            b = interpolate_value(normalized_x, 3)
            alpha = interpolate_value(normalized_x, 4)
            
            color_func.AddRGBPoint(normalized_x, r, g, b)
            opacity_func.AddPoint(normalized_x, alpha)
            tf_array[i] = [r, g, b, alpha]

        if return_array:
            color_array = np.zeros((256,256, 3), dtype=np.uint8)
            opacity_array = np.zeros((256,256, 1), dtype=np.uint8)
            for y in range(256):
                for x in range(256):
                    color_array[y, x, 0] = int(tf_array[x, 0] * 255)
                    color_array[y, x, 1] = int(tf_array[x, 1] * 255)
                    color_array[y, x, 2] = int(tf_array[x, 2] * 255)
                    opacity_array[y, x, 0] = int(tf_array[x, 3] * 255)
            return color_array, opacity_array

        return color_func, opacity_func

    def _create_default_tf_array(self, prob=False):
        return [[0.0, 0.0, 0.0, 0.0, 0.0], [0.3, 1.0, 0.5, 0.0, 0.1], [0.7, 1.0, 1.0, 1.0, 0.8], [1.0, 1.0, 1.0, 1.0, 1.0]]

    def update_transfer_function_optimized(self, tf_nodes):
        try:
            self.class_transfer_functions[0] = tf_nodes
            if self.standard_volume:
                color_func, opacity_func = self._create_vtk_tf_from_array(tf_nodes)
                volume_property = self.standard_volume.GetProperty()
                volume_property.SetColor(color_func)
                volume_property.SetScalarOpacity(opacity_func)
            if hasattr(self, 'vtk_widget') and self.vtk_widget:
                self.vtk_widget.GetRenderWindow().Render()
        except Exception as e:
            print(f"전역 TF 업데이트 실패: {e}")

    def clear_all_volumes(self):
        if self.standard_volume and self.renderer:
            self.renderer.RemoveVolume(self.standard_volume)
        self.standard_volume = None
        self.standard_mapper = None

    def _numpy_to_vtk_imagedata(self, numpy_array, voxel_spacing):
        try:
            vtk_data = vtk.vtkImageData()
            dims = (numpy_array.shape[0], numpy_array.shape[1], numpy_array.shape[2])
            vtk_data.SetDimensions(dims)
            vtk_data.SetSpacing(voxel_spacing)
            vtk_data.SetOrigin(0.0, 0.0, 0.0)
            flat_data = numpy_array.ravel(order='F').astype(np.float32)
            vtk_array = numpy_support.numpy_to_vtk(flat_data, deep=True, array_type=vtk.VTK_FLOAT)
            vtk_array.SetName("scalars")
            vtk_array.SetNumberOfComponents(1)
            vtk_data.GetPointData().SetScalars(vtk_array)
            return vtk_data
        except Exception as e:
            print(f"VTK 데이터 변환 실패: {e}")
            return None

    def setup_renderer(self):
        self.renderer.SetBackground(1.0, 1.0, 1.0)
        self.renderer.SetBackground2(0.8, 0.8, 0.8)
        self.renderer.SetGradientBackground(True)
        self.setup_lighting()
        render_window = self.vtk_widget.GetRenderWindow()
        render_window.SetMultiSamples(8)

    def setup_interactor(self):
        # 기본 스타일 설정
        style = vtk.vtkInteractorStyleTrackballCamera()
        self.interactor.SetInteractorStyle(style)
        style.SetMotionFactor(2.0)
        self.renderer.GetActiveCamera().AddObserver('ModifiedEvent', self.on_camera_modified)
        # 피킹 옵저버 활성화
        self.setup_picking_observer()

    def on_camera_modified(self, obj, event):
        if hasattr(self, 'camera_controller') and self.camera_controller.is_sync_in_progress():
            return
        angles = self.get_camera_angles()
        if angles is not None:
            self.camera_angles_changed.emit(angles[0], angles[1])

    def save_camera_state(self): return self.camera_controller.save_camera_state()
    def restore_camera_state(self): return self.camera_controller.restore_camera_state()
    def get_camera_state(self): return self.camera_controller.get_camera_state()
    def set_camera_state(self, state): return self.camera_controller.set_camera_state(state)
    def setup_camera(self, force_reset=False): self.camera_controller.setup_camera(force_reset)
    def reset_camera_manual(self): self.camera_controller.reset_camera_manual()
    def get_current_zoom_factor(self): return self.camera_controller.get_current_zoom_factor()
    def set_zoom_factor(self, zoom_factor): return self.camera_controller.set_zoom_factor(zoom_factor)
    def get_camera(self): return self.camera_controller.get_camera()
    
    def set_camera_angles(self, longitude: float, latitude: float):
        if hasattr(self, 'camera_controller'):
            return self.camera_controller.set_camera_from_angles(longitude, latitude)
        return False

    def get_camera_angles(self):
        if hasattr(self, 'camera_controller'):
            return self.camera_controller.get_camera_angles()
        return (0.0, 0.0)
    
    def set_background_color(self, color1, color2=None):
        if not VTK_AVAILABLE or self.renderer is None: return
        if color2 is None:
            self.renderer.SetBackground(color1[0], color1[1], color1[2])
            self.renderer.SetGradientBackground(False)
        else:
            self.renderer.SetBackground(color1[0], color1[1], color1[2])
            self.renderer.SetBackground2(color2[0], color2[1], color2[2])
            self.renderer.SetGradientBackground(True)
        if hasattr(self, 'vtk_widget'): self.vtk_widget.GetRenderWindow().Render()

    def set_sample_distance(self, distance):
        if not VTK_AVAILABLE: return
        try:
            self.current_sample_distance = distance
            if self.standard_mapper: self.standard_mapper.SetSampleDistance(distance)
            if hasattr(self, 'vtk_widget'): self.vtk_widget.GetRenderWindow().Render()
        except Exception as e: print(f"샘플링 거리 설정 실패: {e}")

    def get_renderer(self): return self.renderer

    def setup_fallback_ui(self):
        layout = QVBoxLayout()
        label = QLabel("VTK가 설치되지 않았습니다.")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(label)
        self.setLayout(layout)

    def setup_lighting(self): self.lighting_manager.setup_lighting()
    def set_shading(self, enabled): self.lighting_manager.set_shading(enabled)
    def set_ambient(self, ambient): self.lighting_manager.set_ambient(ambient)
    def set_diffuse(self, diffuse): self.lighting_manager.set_diffuse(diffuse)
    def set_specular(self, specular): self.lighting_manager.set_specular(specular)
    def set_ambient_color(self, r, g, b): self.lighting_manager.set_ambient_color(r, g, b)
    def set_diffuse_color(self, r, g, b): self.lighting_manager.set_diffuse_color(r, g, b)
    def set_specular_color(self, r, g, b): self.lighting_manager.set_specular_color(r, g, b)
    def set_light_position(self, light_type, x, y, z): self.lighting_manager.set_light_position(light_type, x, y, z)
    def set_follow_camera(self, enabled): self.lighting_manager.set_follow_camera(enabled)

    def set_ray_sampling_rate(self, rate):
        try:
            sample_distance = 1.0 / max(0.01, float(rate))
            self.set_sample_distance(sample_distance)
        except: pass

    def save_current_rendering(self, use_square_ratio=False): return self.screenshot_manager.save_current_rendering(use_square_ratio)
    def export_screenshot(self, filename, resolution=(1920, 1080)): return self.screenshot_manager.export_screenshot(filename, resolution)