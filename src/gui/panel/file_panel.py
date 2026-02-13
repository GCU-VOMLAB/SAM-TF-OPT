"""
간결화된 파일 로드 패널 - 볼륨 로드 기능만
"""

import os
import numpy as np
from PyQt6.QtWidgets import *
from PyQt6.QtCore import pyqtSignal, Qt

from src.gui.panel.base_panel import BasePanel
from src.gui.dialogs.raw_data_dialog import RawDataDialog
from src.gui.data.volume_loader import VolumeLoader


class FilePanel(BasePanel):
    """간결화된 파일 로드 패널"""
    
    # 시그널 정의
    volume_loaded = pyqtSignal(object)  # 볼륨 데이터 로드 완료
    
    def __init__(self):
        super().__init__("Load Data", collapsible=False)
        self.volume_loader = VolumeLoader() 
        self.volume_data = None
        self.voxel_spacing = (1.0, 1.0, 1.0)
        self.volume_name = None
        
    def setup_content(self):
        """내용 설정"""
        # 로드 버튼
        self.load_volume_btn = QPushButton("📂 Load Volume Data")
        self.load_volume_btn.setMinimumHeight(40)
        self.load_volume_btn.setStyleSheet("""
            QPushButton {
                background-color: #2196F3;
                color: white;
                font-weight: bold;
                border-radius: 5px;
                font-size: 13px;
            }
            QPushButton:hover {
                background-color: #1976D2;
            }
        """)
        self.load_volume_btn.clicked.connect(self.load_volume_data)
        self.content_layout.addWidget(self.load_volume_btn)
        
        # 볼륨 정보 라벨
        self.info_label = QLabel("No volume loaded")
        self.info_label.setStyleSheet("color: #888; padding: 5px;")
        self.info_label.setWordWrap(True)
        self.content_layout.addWidget(self.info_label)
    
    def load_volume_data(self):
        """볼륨 데이터 로드"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Load Volume Data", "./resources/Volume_Data", 
            "All Supported Files (*.nii *.nii.gz *.npy *.raw *.dat);;"
            "Volume Files (*.nii *.nii.gz *.npy);;"
            "Raw Files (*.raw *.dat);;"
            "All Files (*)"
        )
        
        if not file_path:
            return
        
        try:
            raw_params = None
            
            # Raw 파일인 경우 다이얼로그로 파라미터 받기
            if file_path.endswith(('.raw', '.dat')):
                dialog = RawDataDialog(self)
                if dialog.exec() == QDialog.DialogCode.Accepted:
                    raw_params = dialog.get_parameters()
                else:
                    self.emit_status("Raw data load cancelled")
                    return
            
            print(f"[Debug] Loading {file_path}")
            print(f"[Debug] Raw Params: {raw_params}")

            # VolumeLoader로 로드
            self.volume_data, self.voxel_spacing = self.volume_loader.load(
                file_path, raw_params
            )
            
            if self.volume_data is None:
                raise ValueError("볼륨 데이터 처리 실패")
            
            # 정보 업데이트
            filename = os.path.basename(file_path)
            self.volume_name = filename
            shape = self.volume_data.shape
            spacing = self.voxel_spacing
            self.info_label.setText(
                f"📊 {filename}\n"
                f"Shape: {shape[0]} × {shape[1]} × {shape[2]}\n"
                f"Spacing: {spacing[0]:.2f} × {spacing[1]:.2f} × {spacing[2]:.2f}"
            )
            self.info_label.setStyleSheet("color: #4CAF50; padding: 5px;")
            
            # 시그널 발송
            self.volume_loaded.emit(self.volume_data)
            self.emit_status(f"Volume loaded: {filename}")
            
        except Exception as e:
            error_msg = f"Failed to load data: {str(e)}"
            QMessageBox.critical(self, "Error", error_msg)
            self.emit_status("Data load failed")
            self.info_label.setText(f"❌ Load failed: {str(e)}")
            self.info_label.setStyleSheet("color: #f44336; padding: 5px;")