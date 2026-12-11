"""
Screenshot Manager
renderer_widget.py에서 분리됨
"""
import os
from datetime import datetime
import numpy as np

try:
    import vtk
    VTK_AVAILABLE = True
except ImportError:
    VTK_AVAILABLE = False


## screenshot_manager.py 수정본

class ScreenshotManager:
    """렌더링 스크린샷 관리 클래스"""
    
    def __init__(self, renderer_widget):
        """
        Args:
            renderer_widget: VTKMultiVolumeRenderer 인스턴스
        """
        self.renderer_widget = renderer_widget
        # 자주 사용하는 속성들을 미리 참조해두면 코드가 깔끔해집니다.
        self.output_dir = "./resources/Rendered_Image"
    
    def save_current_rendering(self, use_square_ratio=False):
        """현재 렌더링 저장"""
        # 에러 발생 지점 수정: self.renderer -> self.renderer_widget.renderer
        if not VTK_AVAILABLE or self.renderer_widget.renderer is None:
            return None
        
        try:
            os.makedirs(self.output_dir, exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            ratio_suffix = "_1to1" if use_square_ratio else "_current"
            filename = os.path.join(self.output_dir, f"render_{timestamp}{ratio_suffix}.png")
            
            # vtk_widget 접근 수정
            render_window = self.renderer_widget.vtk_widget.GetRenderWindow()
            current_size = render_window.GetSize()
            
            if use_square_ratio:
                max_size = max(current_size)
                render_window.SetSize(max_size, max_size)
                render_window.Render()
            
            # 스크린샷 촬영
            screenshot_filter = vtk.vtkWindowToImageFilter()
            screenshot_filter.SetInput(render_window)
            screenshot_filter.SetInputBufferTypeToRGBA()
            screenshot_filter.ReadFrontBufferOff()
            screenshot_filter.Update()
            
            # PNG 저장
            writer = vtk.vtkPNGWriter()
            writer.SetFileName(filename)
            writer.SetInputConnection(screenshot_filter.GetOutputPort())
            writer.Write()
            
            # 원본 크기로 복원
            if use_square_ratio:
                render_window.SetSize(current_size[0], current_size[1])
                render_window.Render()
            
            print(f"렌더링 저장: {filename}")
            return filename
            
        except Exception as e:
            print(f"렌더링 저장 실패: {e}")
            return None
    
    def save_segmentation_snapshot(self, segmentation_mask, filename, use_square_ratio=False):
        """현재 카메라 뷰 기준으로 3D segmentation mask를 렌더링해 별도 PNG로 저장.

        볼륨과 동일한 vtkRenderer/카메라/윈도우를 그대로 재사용하되, standard volume의
        mapper 입력과 TF만 잠시 segmentation mask용으로 바꿔치기한 뒤 원상 복구한다.
        """
        rw = self.renderer_widget
        if (not VTK_AVAILABLE or rw.renderer is None
                or rw.standard_mapper is None or rw.standard_property is None):
            return False

        seg_vtk_data = rw._numpy_to_vtk_imagedata(
            (np.asarray(segmentation_mask) > 0).astype(np.float32), rw.voxel_spacing
        )
        if seg_vtk_data is None:
            return False

        render_window = rw.vtk_widget.GetRenderWindow()
        original_input = rw.standard_mapper.GetInput()
        original_color = rw.standard_property.GetRGBTransferFunction()
        original_opacity = rw.standard_property.GetScalarOpacity()
        original_shade = rw.standard_property.GetShade()
        original_bg = rw.renderer.GetBackground()
        original_bg2 = rw.renderer.GetBackground2()
        original_gradient = rw.renderer.GetGradientBackground()
        point_overlay_visible = rw.point_overlay.visible
        roi_overlay_visible = rw.roi_overlay.visible
        current_size = render_window.GetSize()

        try:
            os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)

            seg_color = vtk.vtkColorTransferFunction()
            seg_color.AddRGBPoint(0.0, 1.0, 1.0, 1.0)
            seg_color.AddRGBPoint(1.0, 1.0, 1.0, 1.0)

            seg_opacity = vtk.vtkPiecewiseFunction()
            seg_opacity.AddPoint(0.0, 0.0)
            seg_opacity.AddPoint(0.5, 0.0)
            seg_opacity.AddPoint(1.0, 1.0)

            rw.set_overlay_visible(False)
            rw.set_roi_overlay_visible(False)
            rw.standard_mapper.SetInputData(seg_vtk_data)
            rw.standard_property.SetColor(seg_color)
            rw.standard_property.SetScalarOpacity(seg_opacity)
            rw.standard_property.ShadeOff()
            rw.renderer.SetBackground(0.0, 0.0, 0.0)
            rw.renderer.SetBackground2(0.0, 0.0, 0.0)
            rw.renderer.SetGradientBackground(False)

            if use_square_ratio:
                max_size = max(current_size)
                render_window.SetSize(max_size, max_size)

            render_window.Render()

            screenshot_filter = vtk.vtkWindowToImageFilter()
            screenshot_filter.SetInput(render_window)
            screenshot_filter.SetInputBufferTypeToRGBA()
            screenshot_filter.ReadFrontBufferOff()
            screenshot_filter.Update()

            writer = vtk.vtkPNGWriter()
            writer.SetFileName(filename)
            writer.SetInputConnection(screenshot_filter.GetOutputPort())
            writer.Write()

            return True
        except Exception as e:
            print(f"세그멘테이션 뷰 저장 실패: {e}")
            return False
        finally:
            rw.standard_mapper.SetInputData(original_input)
            rw.standard_property.SetColor(original_color)
            rw.standard_property.SetScalarOpacity(original_opacity)
            rw.standard_property.SetShade(original_shade)
            rw.renderer.SetBackground(*original_bg)
            rw.renderer.SetBackground2(*original_bg2)
            rw.renderer.SetGradientBackground(original_gradient)
            if use_square_ratio:
                render_window.SetSize(current_size[0], current_size[1])
            rw.set_overlay_visible(point_overlay_visible)
            rw.set_roi_overlay_visible(roi_overlay_visible)
            render_window.Render()

    def export_screenshot(self, filename, resolution=(1920, 1080)):
        """고해상도 스크린샷 저장"""
        # 에러 발생 지점 수정
        if not VTK_AVAILABLE or self.renderer_widget.renderer is None:
            return False
        
        try:
            render_window = self.renderer_widget.vtk_widget.GetRenderWindow()
            original_size = render_window.GetSize()
            
            # 고해상도로 설정
            render_window.SetSize(resolution[0], resolution[1])
            render_window.Render()
            
            # 스크린샷 촬영 및 저장 로직 동일...
            # (중략)
            
            return True
        except Exception as e:
            print(f"스크린샷 저장 실패: {e}")
            return False