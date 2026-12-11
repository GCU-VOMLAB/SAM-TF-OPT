import sys
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

# ✅ Windows 호환성 개선
if sys.platform == "win32":
    # Windows는 forkserver를 지원하지 않음
    os.environ["JOBLIB_START_METHOD"] = "loky"
else:
    os.environ["JOBLIB_START_METHOD"] = "forkserver"

# 기존 VTK 설정
os.environ['LIBGL_ALWAYS_SOFTWARE'] = '1'
os.environ['MESA_GL_VERSION_OVERRIDE'] = '3.2'
os.environ['VTK_USE_OSMESA'] = '1'

def main():
    # ⭐ SAM3 모델은 SAMWrapper에서 자동으로 캐시 확인 및 다운로드 처리
    # 별도의 check_and_download_model() 함수 호출 불필요
    
    """메인 함수"""
    os.environ['TORCH_CUDA_ARCH_LIST'] = '8.6'
    
    # PyQt6 애플리케이션 생성
    from PyQt6.QtWidgets import QApplication
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QPalette, QColor
    
    app = QApplication(sys.argv)
    
    # 스타일 설정
    app.setStyle('Fusion')
    
    # 다크 테마 적용
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(53, 53, 53))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(255, 255, 255))
    palette.setColor(QPalette.ColorRole.Base, QColor(25, 25, 25))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(53, 53, 53))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(0, 0, 0))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(255, 255, 255))
    palette.setColor(QPalette.ColorRole.Text, QColor(255, 255, 255))
    palette.setColor(QPalette.ColorRole.Button, QColor(53, 53, 53))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(255, 255, 255))
    palette.setColor(QPalette.ColorRole.BrightText, QColor(255, 0, 0))
    palette.setColor(QPalette.ColorRole.Link, QColor(42, 130, 218))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(42, 130, 218))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(0, 0, 0))
    app.setPalette(palette)
    
    # ⭐ 메인 윈도우 생성 - 절대 import 경로 사용
    from src.main_window import VolumeRenderingMainWindow
    
    window = VolumeRenderingMainWindow()
    window.show()
    
    try:
        exit_code = app.exec()
    except KeyboardInterrupt:
        print("\n⚠️ Keyboard interrupt detected")
        exit_code = 0
    finally:
        # 강제 가비지 컬렉션
        import gc
        gc.collect()
    
    return exit_code

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
