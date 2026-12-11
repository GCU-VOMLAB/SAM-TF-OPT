"""Qt workers for HDCT saliency checks and optimization."""

from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import (
    QObject,
    QMutex,
    QWaitCondition,
    pyqtSignal,
    pyqtSlot,
)

from src.core.hdct_saliency_backend import (
    HDCTSaliencyBackend,
    compute_roi_saliency,
)
from src.core.image_saliency_optimizer import ImageSaliencyOptimizer


class HDCTSaliencyCheckWorker(QObject):
    """Run one HDCT evaluation without blocking the GUI thread."""

    result_ready = pyqtSignal(object, float, str)
    error_occurred = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(
        self,
        image_path,
        output_path,
        normalized_roi,
        score_mode="absolute",
        parent=None,
    ):
        super().__init__(parent)
        self.image_path = Path(image_path)
        self.output_path = Path(output_path)
        self.normalized_roi = tuple(normalized_roi)
        self.score_mode = score_mode

    @pyqtSlot()
    def run(self):
        try:
            backend = HDCTSaliencyBackend()
            saliency_map = backend.compute(
                self.image_path, self.output_path
            )
            score = compute_roi_saliency(
                saliency_map,
                self.normalized_roi,
                mode=self.score_mode,
            )
            self.result_ready.emit(
                saliency_map, score, str(self.output_path.resolve())
            )
        except Exception as exc:
            self.error_occurred.emit(str(exc))
        finally:
            self.finished.emit()


class ImageSaliencyOptimizationWorker(QObject):
    """Run opacity-only Nelder-Mead with GUI-thread VTK rendering."""

    request_render_sync = pyqtSignal(list)
    progress = pyqtSignal(int, float, float)
    result_ready = pyqtSignal(list)
    summary_ready = pyqtSignal(object)
    error_occurred = pyqtSignal(str)
    finished = pyqtSignal()

    requires_current_render_size = True

    def __init__(
        self,
        initial_nodes,
        normalized_roi,
        target_saliency,
        score_mode,
        max_iterations=10,
        tolerance=1e-4,
        opacity_step=5.0 / 255.0,
        volume_name="Volume",
        segmentation_visibility_optimizer=None,
        parent=None,
    ):
        super().__init__(parent)
        self.initial_nodes = initial_nodes
        self.normalized_roi = tuple(normalized_roi)
        self.target_saliency = float(target_saliency)
        self.score_mode = score_mode
        self.max_iterations = int(max_iterations)
        self.tolerance = float(tolerance)
        self.opacity_step = float(opacity_step)
        self.volume_name = str(volume_name)
        self.segmentation_visibility_optimizer = segmentation_visibility_optimizer

        self.sync_mutex = QMutex()
        self.sync_condition = QWaitCondition()
        self.latest_image_path = None
        self.render_timeout_ms = 30000

    def _request_render(self, nodes):
        self.sync_mutex.lock()
        self.latest_image_path = None
        self.request_render_sync.emit(nodes)
        signaled = self.sync_condition.wait(
            self.sync_mutex, self.render_timeout_ms
        )
        image_path = self.latest_image_path
        self.sync_mutex.unlock()

        if not signaled or not image_path:
            raise RuntimeError(
                "Timed out while waiting for the VTK rendering."
            )
        return image_path

    def set_rendered_image(self, path):
        self.sync_mutex.lock()
        self.latest_image_path = path
        self.sync_condition.wakeAll()
        self.sync_mutex.unlock()

    def _on_progress(self, info):
        self.progress.emit(
            int(info["evaluation"]),
            float(info["score"]),
            float(info["loss"]),
        )

    @pyqtSlot()
    def run(self):
        import time
        start_time = time.time()
        backend = None
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            safe_volume_name = self.volume_name.replace(" ", "_")
            result_dir = (
                Path("./resources/results")
                / f"{timestamp}_ImageSaliency_{safe_volume_name}"
            )
            # PersistentHDCTSaliencyBackend reuses one MATLAB process across
            # every Nelder-Mead evaluation; the 32-bit SQBMatrixPredict MEX
            # (built with /openmp) has crashed that shared process with an
            # access violation after repeated calls. Spawning a fresh
            # MATLAB process per evaluation avoids the accumulated state
            # that triggers it, at the cost of per-evaluation startup time.
            backend = HDCTSaliencyBackend()
            optimizer = ImageSaliencyOptimizer(
                initial_nodes=self.initial_nodes,
                normalized_roi=self.normalized_roi,
                target_saliency=self.target_saliency,
                score_mode=self.score_mode,
                render_callback=self._request_render,
                saliency_backend=backend,
                result_dir=result_dir,
                max_iterations=self.max_iterations,
                tolerance=self.tolerance,
                opacity_step=self.opacity_step,
                progress_callback=self._on_progress,
                segmentation_visibility_optimizer=self.segmentation_visibility_optimizer,
            )
            best_nodes, summary = optimizer.optimize()

            # Ensure the final state shown in the GUI is the best evaluation,
            # not merely SciPy's last simplex candidate.
            self._request_render(best_nodes)
            self.summary_ready.emit(summary)
            self.result_ready.emit(best_nodes)
        except Exception as exc:
            try:
                self._request_render(self.initial_nodes)
            except Exception:
                pass
            self.error_occurred.emit(str(exc))
        finally:
            elapsed = time.time() - start_time
            print(f"⏱️ Image saliency optimization time: {elapsed*1000:.0f}ms ({elapsed:.2f}s)")
            if backend is not None:
                backend.close()
            self.finished.emit()
