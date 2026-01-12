# src/core/sam_service.py
from PyQt6.QtCore import QObject, QThread, pyqtSignal, pyqtSlot, Qt
import traceback

class _SAMWorker(QObject):
    loaded = pyqtSignal()
    predicted = pyqtSignal(object)
    error = pyqtSignal(str)

    @pyqtSlot()
    def load(self):
        try:
            from src.core.sam_wrapper import SAMWrapper
            if not hasattr(self, "_sam") or self._sam is None:
                self._sam = SAMWrapper()
            self._sam.load_model()
            self.loaded.emit()
        except Exception:
            self.error.emit(traceback.format_exc())

    @pyqtSlot(str, object, object)
    def predict(self, image_path, points, labels):
        try:
            if not hasattr(self, "_sam") or self._sam is None:
                from src.core.sam_wrapper import SAMWrapper
                self._sam = SAMWrapper()
                self._sam.load_model()
            mask = self._sam.predict(image_path, points, labels)
            self.predicted.emit(mask)
        except Exception:
            self.error.emit(traceback.format_exc())


class SAMService(QObject):
    # UI가 받는 시그널
    loaded = pyqtSignal()
    predicted = pyqtSignal(object)
    error = pyqtSignal(str)

    # UI -> worker 트리거용 시그널
    _req_load = pyqtSignal()
    _req_predict = pyqtSignal(str, object, object)

    def __init__(self, parent=None):
        super().__init__(parent)

        self._thread = QThread(self)
        self._worker = _SAMWorker()
        self._worker.moveToThread(self._thread)

        # 트리거 시그널을 worker 슬롯에 연결 (QueuedConnection)
        self._req_load.connect(self._worker.load, type=Qt.ConnectionType.QueuedConnection)
        self._req_predict.connect(self._worker.predict, type=Qt.ConnectionType.QueuedConnection)

        # worker 결과를 외부로 전달
        self._worker.loaded.connect(self.loaded)
        self._worker.predicted.connect(self.predicted)
        self._worker.error.connect(self.error)

        self._thread.start()

    def shutdown(self):
        self._thread.quit()
        self._thread.wait()

    def load_async(self):
        self._req_load.emit()

    def predict_async(self, image_path, points, labels):
        self._req_predict.emit(image_path, points, labels)
