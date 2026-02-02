import time
import numpy as np
import PIL.Image
from PyQt6.QtCore import QObject, pyqtSignal, QMutex, QWaitCondition
import os 

class OptimizationWorker(QObject):
    """
    백그라운드에서 최적화 루프를 실행하는 워커.
    렌더링이 필요할 때만 메인 스레드와 동기화(Sync)합니다.
    """
    finished = pyqtSignal()
    result_ready = pyqtSignal(list)
    error_occurred = pyqtSignal(str)
    
    # 메인 스레드에게 "렌더링하고 이미지 경로 줘" 요청
    request_render_sync = pyqtSignal(list) # arg: new_tf_nodes

    def __init__(self, optimizer, sam_wrapper, gt_mask, gt_text_mask,points_2d, projected_2d_points, text_points_2d, projected_text_2d_points):
        super().__init__()
        self.optimizer = optimizer
        self.sam = sam_wrapper
        self.gt_mask = gt_mask
        self.gt_text_mask = gt_text_mask
        self.points_2d = points_2d  # SAM 입력용 포인트 [[x,y], ...]
        self.projected_2d_points = projected_2d_points

        self.text_points_2d = text_points_2d
        self.projected_text_2d_points = projected_text_2d_points
        
        self.save_dir = "./resources/optimization_images/"

        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
        
        # 동기화 도구
        self.sync_mutex = QMutex()
        self.sync_condition = QWaitCondition()
        self.latest_image_path = None
        
        # SAM 입력 라벨 (모두 Positive로 가정)
        self.input_labels = [1] * (len(self.points_2d) // 2) # SAM expects list of int labels

    def run(self):
        try:
            print("🧵 Optimization Worker Started")
            
            # Optimizer 실행 (콜백으로 self.calculate_step_loss 전달)
            final_nodes = self.optimizer.optimize(
                loss_callback=self.calculate_step_loss
            )
            
            self.result_ready.emit(final_nodes)
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.error_occurred.emit(str(e))
        finally:
            self.finished.emit()

    def calculate_step_loss(self, params):
        """
        Optimizer 내부에서 호출되는 콜백.
        1. TF 적용 및 렌더링 요청 (Main Thread)
        2. 대기 (Wait)
        3. 이미지 받아서 SAM 예측 (Worker Thread)
        4. Loss 반환
        """
        # --- 1. TF 노드 생성 ---
        new_nodes = self.optimizer._apply_all_tents_to_nodes(params)

        # --- 2. 메인 스레드에 렌더링 요청 및 대기 ---
        self.sync_mutex.lock()
        self.latest_image_path = None
        self.request_render_sync.emit(new_nodes) # 시그널 발송
        
        # 메인 스레드가 set_rendered_image를 호출할 때까지 멈춤
        self.sync_condition.wait(self.sync_mutex) 
        
        image_path = self.latest_image_path
        self.sync_mutex.unlock()

        if not image_path:
            return 1.0 # 에러 시 높은 Loss 반환

        # --- 3. SAM 예측 (이미지 경로 사용) ---
        # Worker 스레드에서 수행 (CPU/GPU 부하 분산)
        # points 형식을 SAMWrapper에 맞게 변환 필요
        # (wrapper가 [[points]] 형태를 원하면 맞춰줌)
        
        # SAM Wrapper가 이미 로드되어 있다고 가정
        pred_mask = self.sam.predict(
            image_path, 
            self.points_2d, 
            self.input_labels
        )
        # text_pred_mask = self.sam.predict_text(
        #     image_path,

        # )
        # save predicted mask for debugging
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        pred_image = PIL.Image.fromarray((pred_mask * 255).astype(np.uint8))
        pred_image.save(os.path.join(self.save_dir, f"pred_mask_{timestamp}.png"))

        if pred_mask is None:
            return 10.0

        # --- 4. Loss 계산 (IoU 등) ---
        loss = self._compute_geometric_loss(pred_mask, self.projected_2d_points)
        # print(f"📉 Step Loss: {loss:.4f}")
        return loss

    def set_rendered_image(self, path):
        """메인 스레드가 렌더링 완료 후 호출하는 함수"""
        self.sync_mutex.lock()
        self.latest_image_path = path
        self.sync_condition.wakeAll() # 워커 스레드 깨우기
        self.sync_mutex.unlock()

    # def _compute_geometric_loss(self, mask, points_2d):
        # """
        # [목표]
        # 1. 모든 점을 포함해야 함 (Coverage)
        # 2. 가능한 영역이 작아야 함 (Compactness)
        # mask [H,W] shape
        # points_2d tuple(list[[x,y],[x,y]]) shape
        # """
        # h, w = mask.shape
        
        # # --- 1. Coverage Loss (Recall) ---
        # # 점이 마스크(True) 위에 없으면 강력한 페널티
        # missed_points = 0
        # total_points = len(points_2d)
        
        # for pt in points_2d:
        #     x, y = int(pt[0]), int(pt[1])
        #     x = min(max(0, x), w-1)
        #     y = min(max(0, y), h-1)
            
        #     if mask[y, x] == 0: # 마스크가 덮지 못함
        #         missed_points += 1
        
        # # 놓친 비율 (0.0 ~ 1.0)
        # coverage_ratio = missed_points / total_points if total_points > 0 else 0
        
        # # --- 2. Compactness Loss (Size) ---
        # # 전체 화면 대비 마스크 면적 비율 (0.0 ~ 1.0)
        # mask_size_ratio = np.sum(mask) / (h * w)
        
        # # --- 가중치 설정 ---
        # # Coverage는 절대적이어야 하므로 매우 큰 가중치 부여
        # # Size는 Coverage가 만족된 상태에서 줄여나가도록 상대적으로 작은 가중치
        
        # w_coverage = 10.0  # 점을 놓치면 Loss 폭발
        # w_size = 1.0       # 점을 다 잡았다면, 크기를 줄이는 방향으로 유도

        # total_loss = (w_coverage * coverage_ratio) + (w_size * mask_size_ratio)
        
        # # 디버깅용 출력 (선택사항)
        # # print(f"   [Details] Missed: {missed_points}/{total_points}, SizeRatio: {mask_size_ratio:.4f}")
        
        # return total_loss
    
    def _compute_geometric_loss(self, mask: np.ndarray, points_2d: list[tuple[int, int]]) -> dict:
        from scipy.ndimage import distance_transform_edt
        """
        3-component geometric loss for predicted 2D segmentation mask.

        Args:
            mask:       (H, W) binary mask, dtype bool or uint8 {0, 1}
            points_2d:  list of (x, y) tuples — ground-truth 2D points rendered from 3D plane.

        Returns:
            dict with keys:
                'total_loss'              : scalar total
                'inclusion_penalty'       : distance-based penalty for out-of-mask points
                'minimum_area_loss'       : normalized mask area
                'boundary_distance_loss'  : penalty when points sit too close to mask edge
        """
        h, w = mask.shape
        mask_bool = mask.astype(bool)

        # ─── list[tuple] → 클램핑된 pixel index 배열로 변환 ────────────────
        # px, py를 각각 1D array로 구성하여 이후 벡터 연산에 사용
        px = np.clip(np.array([p[0] for p in points_2d], dtype=np.int32), 0, w - 1)  # (N,)
        py = np.clip(np.array([p[1] for p in points_2d], dtype=np.int32), 0, h - 1)  # (N,)
        N = len(points_2d)

        # ──────────────────────────────────────────────────────────────────
        # 1. INCLUSION PENALTY
        # ──────────────────────────────────────────────────────────────────
        dist_to_mask = distance_transform_edt(~mask_bool)        # (H, W), 마스크 내부 = 0
        point_distances = dist_to_mask[py, px]                   # (N,)

        diagonal = np.sqrt(h ** 2 + w ** 2)
        normalized_distances = point_distances / diagonal        # (N,), 0 ~ 1

        inclusion_penalty = np.mean(normalized_distances)        # scalar

        # ──────────────────────────────────────────────────────────────────
        # 2. MINIMUM AREA LOSS
        # ──────────────────────────────────────────────────────────────────
        mask_area_ratio = np.sum(mask_bool) / (h * w)           # (0 ~ 1)

        inside_mask = mask_bool[py, px]                          # (N,) bool
        inclusion_rate = np.mean(inside_mask)                    # 1.0이면 모든 점 포함

        minimum_area_loss = inclusion_rate * mask_area_ratio     # scalar

        # ──────────────────────────────────────────────────────────────────
        # 3. BOUNDARY DISTANCE LOSS
        # ──────────────────────────────────────────────────────────────────
        dist_to_boundary_inside = distance_transform_edt(mask_bool)  # (H, W)

        margin_radius = 0.02 * min(h, w)

        point_boundary_dist = dist_to_boundary_inside[py, px]    # (N,)

        boundary_penalty_per_point = np.maximum(
            0.0,
            (margin_radius - point_boundary_dist) / margin_radius
        )                                                        # (N,)

        # 외부 점은 boundary loss에서 제외
        boundary_penalty_per_point = boundary_penalty_per_point * inside_mask

        boundary_distance_loss = np.mean(boundary_penalty_per_point)  # scalar

        # ──────────────────────────────────────────────────────────────────
        # TOTAL LOSS
        # ──────────────────────────────────────────────────────────────────
        w_inclusion  = 10.0
        w_boundary   = 5.0
        w_area       = 1.0

        total_loss = (
            w_inclusion * inclusion_penalty
            + w_boundary * boundary_distance_loss
            + w_area    * minimum_area_loss
        )

        return {
            'total_loss':             total_loss,
            'inclusion_penalty':      inclusion_penalty,
            'minimum_area_loss':      minimum_area_loss,
            'boundary_distance_loss': boundary_distance_loss,
        }