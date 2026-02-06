import time
import numpy as np
import PIL.Image
from PyQt6.QtCore import QObject, pyqtSignal, QMutex, QWaitCondition
import os 
import vtk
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

    def __init__(self, optimizer, sam_wrapper, gt_mask, gt_text_mask, 
                points_2d, projected_2d_points, initial_3d_points,
                text_points_2d, projected_text_2d_points):
        super().__init__()
        self.optimizer = optimizer
        self.sam = sam_wrapper
        self.gt_mask = gt_mask
        self.gt_text_mask = gt_text_mask
        self.points_2d = points_2d
        self.projected_2d_points = projected_2d_points
        self.feature_analyzer = None 
        self.initial_3d_points = initial_3d_points
        self.text_points_2d = text_points_2d
        self.projected_text_2d_points = projected_text_2d_points

        self.save_dir = "./resources/optimization_images/"
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
        
        # ⭐ 새로운 결과 폴더 변수들
        self.result_base_dir = None
        self.rendering_dir = None
        self.sam_masks_dir = None
        self.tf_graphs_dir = None
        self.points_overlay_dir = None
        self.iteration_counter = 0

        # 동기화 도구
        self.sync_mutex = QMutex()
        self.sync_condition = QWaitCondition()
        self.latest_image_path = None

        self.converged = False

        # ⭐ 이 두 줄 추가
        self.use_pytorch = False
        self.pytorch_optimizer = None


    def set_pytorch_optimizer(self, volume_data, spacing, initial_nodes, camera_info, 
                                feature_analyzer=None, use_vtk_rendering=True, vtk_resolution=None):
        """
        ⭐ PyTorch Optimizer 설정 (3D points 직접 전달)
        
        Args:
            volume_data: numpy array (X, Y, Z)
            spacing: tuple (sx, sy, sz)
            initial_nodes: list of [intensity, R, G, B, A]
            camera_info: dict with camera parameters
            feature_analyzer: VolumeFeatureAnalyzer instance (optional)
        """
        from src.core.diff_optimizer import DiffOptimizer
        import torch
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # ⭐ 3D points를 직접 전달 (2D projection 결과 아님!)
        self.pytorch_optimizer = DiffOptimizer(
            volume_data=volume_data,
            spacing=spacing,
            initial_nodes=initial_nodes,
            camera_info=camera_info,
            sam_wrapper=self.sam,
            projection_points_3d=self.initial_3d_points,  # ⭐ 3D coordinates!
            device=device,
            feature_analyzer=feature_analyzer,  # ⭐ Ray-casting을 위한 analyzer
            use_vtk_rendering=use_vtk_rendering,
            vtk_resolution=vtk_resolution
        )

    def setup_result_folders(self):
        """Optimization 시작 시 결과 저장 폴더 구조 생성"""
        from datetime import datetime
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.result_base_dir = f"./resources/results/{timestamp}"
        
        self.rendering_dir = os.path.join(self.result_base_dir, "rendering")
        self.sam_masks_dir = os.path.join(self.result_base_dir, "sam_masks")
        self.tf_graphs_dir = os.path.join(self.result_base_dir, "tf_graphs")
        self.points_overlay_dir = os.path.join(self.result_base_dir, "points_overlay")
        
        for folder in [self.rendering_dir, self.sam_masks_dir, 
                        self.tf_graphs_dir, self.points_overlay_dir]:
            os.makedirs(folder, exist_ok=True)
        
        print(f"📁 Result folders created: {self.result_base_dir}")
        self.iteration_counter = 0
        return self.result_base_dir

    def save_reprojected_gt_mask(self, renderer):
        """GT Mask를 현재 view에 reprojection하여 저장 (optimization 시작 시 1회)"""
        if self.result_base_dir is None:
            return
        
        try:
            projection_results = self.project_3d_to_current_view_with_indices(
                self.initial_3d_points, renderer
            )
            
            if not projection_results:
                print("⚠️ No points to reproject for GT mask")
                return
            
            pts_2d = [p[1] for p in projection_results]
            render_window = renderer.vtk_widget.GetRenderWindow()
            width, height = render_window.GetSize()
            
            reprojected_mask = np.zeros((height, width), dtype=np.uint8)
            
            for x, y in pts_2d:
                if 0 <= x < width and 0 <= y < height:
                    for dy in range(-3, 4):
                        for dx in range(-3, 4):
                            if dx*dx + dy*dy <= 9:
                                nx, ny = x + dx, y + dy
                                if 0 <= nx < width and 0 <= ny < height:
                                    reprojected_mask[ny, nx] = 255
            
            save_path = os.path.join(self.result_base_dir, "reprojected_gt_mask.png")
            PIL.Image.fromarray(reprojected_mask).save(save_path)
            print(f"💾 Reprojected GT mask saved: {save_path}")
            
        except Exception as e:
            print(f"❌ Failed to save reprojected GT mask: {e}")
            import traceback
            traceback.print_exc()

    def save_iteration_results(self, image_path, full_mask, visible_mask, 
                                new_nodes, visible_samples, all_samples):
        """각 iteration 결과 저장"""
        if self.result_base_dir is None:
            return
        
        self.iteration_counter += 1
        iter_num = self.iteration_counter
        
        try:
            # 1. Rendering 이미지 복사
            if image_path and os.path.exists(image_path):
                import shutil
                rendering_dest = os.path.join(self.rendering_dir, f"iter_{iter_num:03d}.png")
                shutil.copy(image_path, rendering_dest)
            
            # 2. SAM masks 저장
            if full_mask is not None:
                full_mask_img = PIL.Image.fromarray((full_mask * 255).astype(np.uint8))
                full_mask_img.save(os.path.join(self.sam_masks_dir, f"full_mask_iter_{iter_num:03d}.png"))
            
            if visible_mask is not None:
                visible_mask_img = PIL.Image.fromarray((visible_mask * 255).astype(np.uint8))
                visible_mask_img.save(os.path.join(self.sam_masks_dir, f"visible_mask_iter_{iter_num:03d}.png"))
            
            # 3. TF Graph 저장
            self._save_tf_graph(new_nodes, iter_num)
            
            # 4. Points Overlay 저장
            self._save_points_overlay(image_path, visible_samples, all_samples, iter_num)
            
        except Exception as e:
            print(f"⚠️ Failed to save iteration {iter_num} results: {e}")

    def _save_tf_graph(self, nodes, iter_num):
        """TF Graph 시각화 저장"""
        import matplotlib.pyplot as plt
        
        try:
            opacity_lut = np.zeros(256)
            sorted_nodes = sorted(nodes, key=lambda x: x[0])
            
            for i in range(256):
                intensity = i / 255.0
                if intensity <= sorted_nodes[0][0]:
                    opacity_lut[i] = sorted_nodes[0][4]
                elif intensity >= sorted_nodes[-1][0]:
                    opacity_lut[i] = sorted_nodes[-1][4]
                else:
                    for j in range(len(sorted_nodes) - 1):
                        if sorted_nodes[j][0] <= intensity <= sorted_nodes[j+1][0]:
                            t = (intensity - sorted_nodes[j][0]) / (sorted_nodes[j+1][0] - sorted_nodes[j][0])
                            opacity_lut[i] = sorted_nodes[j][4] * (1-t) + sorted_nodes[j+1][4] * t
                            break
            
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.bar(range(256), opacity_lut, width=1, color='gray', alpha=0.8)
            
            for node in sorted_nodes:
                if node[4] > 0:
                    x = int(node[0] * 255)
                    y = node[4]
                    ax.plot(x, y, 'ro', markersize=8)
            
            ax.set_xlabel('Intensity (0-255)')
            ax.set_ylabel('Opacity (0-1)')
            ax.set_title(f'Transfer Function - Iteration {iter_num}')
            ax.set_ylim(0, 1)
            ax.set_xlim(0, 255)
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            
            save_path = os.path.join(self.tf_graphs_dir, f"iter_{iter_num:03d}.png")
            plt.savefig(save_path, dpi=100)
            plt.close()
            
        except Exception as e:
            print(f"⚠️ TF graph save failed: {e}")

    def _save_points_overlay(self, image_path, visible_samples, all_samples, iter_num):
        """렌더링 이미지 위에 visible(초록)/invisible(빨강) 포인트 표시"""
        from PIL import ImageDraw
        
        try:
            if not image_path or not os.path.exists(image_path):
                return
            
            img = PIL.Image.open(image_path).convert('RGB')
            draw = ImageDraw.Draw(img)
            
            visible_indices = set([s['idx'] for s in visible_samples]) if visible_samples else set()
            
            for sample in all_samples:
                pt = sample['pt']
                idx = sample['idx']
                x, y = int(pt[0]), int(pt[1])
                
                color = (0, 255, 0) if idx in visible_indices else (255, 0, 0)
                radius = 5
                
                draw.ellipse([x-radius, y-radius, x+radius, y+radius], 
                            fill=color, outline=(255, 255, 255), width=2)
            
            save_path = os.path.join(self.points_overlay_dir, f"iter_{iter_num:03d}.png")
            img.save(save_path)
            
        except Exception as e:
            print(f"⚠️ Points overlay save failed: {e}")

    def sample_representative_points(self, points_2d, k=5):
        """
        Centroid + Extremes 샘플링
        중심 1개 + 가장 먼 점들 선택
        """
        points = np.array(points_2d)
        
        if len(points) <= k:
            return points.tolist()
        
        # 1. Centroid (무조건 포함)
        centroid = points.mean(axis=0)
        samples = [centroid]
        
        # 2. Centroid에서 가장 먼 점
        distances = np.linalg.norm(points - centroid, axis=1)
        farthest_idx = distances.argmax()
        samples.append(points[farthest_idx])
        
        # 3. 나머지 k-2개는 Farthest Point Sampling
        for _ in range(k - 2):
            min_dists = np.min([
                np.linalg.norm(points - s, axis=1) 
                for s in samples
            ], axis=0)
            next_idx = min_dists.argmax()
            samples.append(points[next_idx])
        
        return np.array(samples).astype(int).tolist()
    
    def project_3d_to_current_view(self, points_3d, renderer):
        """
        3D world coordinates → 현재 view의 2D display coordinates
        """
        if points_3d is None or len(points_3d) == 0 or renderer is None:
            return []
        
        coordinate = vtk.vtkCoordinate()
        coordinate.SetCoordinateSystemToWorld()
        
        render_window = renderer.vtk_widget.GetRenderWindow()
        width, height = render_window.GetSize()
        
        projected = []
        for p in points_3d:
            coordinate.SetValue(float(p[0]), float(p[1]), float(p[2]))
            display = coordinate.GetComputedDisplayValue(renderer.renderer)
            
            # VTK 좌표 → Image 좌표 변환
            x_pixel = int(display[0])
            y_pixel = int(height - display[1] - 1)
            
            # 화면 안에 있는 점만 추가
            if 0 <= x_pixel < width and 0 <= y_pixel < height:
                projected.append((x_pixel, y_pixel))
        
        return projected

    def sample_grid_representative_points(self, projection_results, grid_size=3):
        """
        ⭐ [수정 1] Grid 기반 샘플링
        투영된 점들의 Bounding Box를 기준으로 Grid를 나누고, 
        각 Grid 격자점(Node)에서 가장 가까운 '실제 투영된 점'을 선택합니다.
        
        Args:
            projection_results: list of (original_idx, (x, y))
            grid_size: 3 -> 3x3 grid (최대 9개 포인트)
            
        Returns:
            list of dict: [{'idx': original_3d_idx, 'pt': (x, y)}, ...]
        """
        if not projection_results:
            return []

        # 좌표 추출
        coords = np.array([p[1] for p in projection_results]) # (N, 2)
        original_indices = np.array([p[0] for p in projection_results])
        
        min_x, min_y = coords.min(axis=0)
        max_x, max_y = coords.max(axis=0)
        
        # Grid 생성 (여백을 조금 두고 생성)
        x_grid = np.linspace(min_x, max_x, grid_size)
        y_grid = np.linspace(min_y, max_y, grid_size)
        
        sampled_candidates = []
        
        # 각 Grid 교차점에 대해 가장 가까운 실제 점 찾기
        for gx in x_grid:
            for gy in y_grid:
                grid_point = np.array([gx, gy])
                
                # 거리 계산 (Euclidean)
                dists = np.linalg.norm(coords - grid_point, axis=1)
                nearest_idx_in_arr = np.argmin(dists)
                
                real_idx = original_indices[nearest_idx_in_arr]
                real_pt = tuple(coords[nearest_idx_in_arr])
                
                # 중복 방지를 위해 추가 (이미 뽑힌 인덱스인지 확인 필요 시 set 사용)
                sampled_candidates.append({
                    'idx': real_idx,   # 3D 좌표 조회를 위한 인덱스
                    'pt': real_pt      # 2D SAM 입력을 위한 좌표 (x, y)
                })
        
        # 중복 제거 (한 점이 여러 Grid 점에 가까울 수 있음)
        unique_samples = []
        seen_indices = set()
        for cand in sampled_candidates:
            if cand['idx'] not in seen_indices:
                seen_indices.add(cand['idx'])
                unique_samples.append(cand)
                
        return unique_samples


    def run(self):
            try:
                # ⭐ Setup result folders at start
                self.setup_result_folders()
                
                # ⭐ Save reprojected GT mask (once)
                if hasattr(self, 'renderer_ref') and self.renderer_ref:
                    self.save_reprojected_gt_mask(self.renderer_ref)
                
                if self.use_pytorch and self.pytorch_optimizer:
                    final_nodes = self._run_pytorch_optimization()
                else:
                    final_nodes = self._run_nelder_mead_optimization()
                
                self.result_ready.emit(final_nodes)
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.error_occurred.emit(str(e))
            finally:
                self.finished.emit()

    def _run_nelder_mead_optimization(self):
        """기존 Nelder-Mead 최적화 (시그널은 run()에서 처리)"""
        return self.optimizer.optimize(loss_callback=self.calculate_step_loss)


    def _run_pytorch_optimization(self):
        """
        PyTorch 최적화 실행 (VTK 렌더링 동기화 지원)
        """
        num_iterations = 100
        
        for i in range(num_iterations):
            # ⭐⭐⭐ [핵심] VTK 렌더링 사용 시 이미지 먼저 요청 ⭐⭐⭐
            if self.pytorch_optimizer.use_vtk_rendering:
                current_nodes = self.pytorch_optimizer.get_current_nodes()
                
                # VTK 렌더링 요청 (동기화)
                self.sync_mutex.lock()
                self.latest_image_path = None
                self.request_render_sync.emit(current_nodes)
                is_signaled = self.sync_condition.wait(self.sync_mutex, 5000)  # 5초 대기
                image_path = self.latest_image_path
                self.sync_mutex.unlock()
                
                if not is_signaled or not image_path:
                    print(f"⚠️ VTK rendering timeout at iteration {i+1}")
                    continue
                
                # ⭐ VTK 이미지를 optimizer에 주입
                self.pytorch_optimizer.set_external_image(image_path)
            
            # Optimization step 실행
            result = self.pytorch_optimizer.optimize_step()
            
            # 렌더링 대기 중이면 스킵
            if result.get('waiting_for_render', False):
                print(f"⏳ Waiting for VTK rendering at iteration {i+1}...")
                continue
            
            print(f"[PyTorch] Iteration {i+1}/{num_iterations}: Loss={result['loss']:.4f}")
            
            # ⭐ Save iteration results (if optimizer has mask data)
            if hasattr(self.pytorch_optimizer, 'last_full_mask'):
                self.save_iteration_results(
                    image_path=image_path if not self.pytorch_optimizer.use_vtk_rendering else self.latest_image_path,
                    full_mask=self.pytorch_optimizer.last_full_mask,
                    visible_mask=self.pytorch_optimizer.last_visible_mask,
                    new_nodes=result['nodes'],
                    visible_samples=self.pytorch_optimizer.last_visible_samples,
                    all_samples=self.pytorch_optimizer.last_grid_samples
                )

            # ⭐ Converged 체크
            if result.get('converged', False):
                print(f"✅ Early stopping at iteration {i+1}")
                break
            
            # 10번마다 중간 렌더링 업데이트 (선택사항)
            if (i + 1) % 10 == 0 and not self.pytorch_optimizer.use_vtk_rendering:
                self.request_render_sync.emit(result['nodes'])
        
        
        return self.pytorch_optimizer.get_best_nodes()



    def calculate_step_loss(self, params):
        if self.converged:
            return 0.0

        # --- 1. TF 적용 및 렌더링 ---
        new_nodes = self.optimizer._apply_all_tents_to_nodes(params)
        avg_opacity = np.mean(params)

        self.sync_mutex.lock()
        self.latest_image_path = None
        self.request_render_sync.emit(new_nodes)
        is_signaled = self.sync_condition.wait(self.sync_mutex, 2000)
        image_path = self.latest_image_path
        renderer = getattr(self, 'renderer_ref', None)
        self.sync_mutex.unlock()

        if not is_signaled or not image_path:
            return 10.0

        try:
            # --- 2. 이미지 로드 ---
            pil_image = PIL.Image.open(image_path).convert('L')
            img_arr = np.array(pil_image) / 255.0
            h, w = img_arr.shape

            # --- 3. 3D 투영 및 Grid Sampling ---
            projection_results = self.project_3d_to_current_view_with_indices(
                self.initial_3d_points, renderer
            )
            
            if not projection_results:
                return 10.0

            # Grid Sampling (16개 내외 대표점 추출)
            grid_samples = self.sample_grid_representative_points(
                projection_results, grid_size=4
            )
            
            # --- 4. [핵심] Visibility Check & 분류 ---
            visible_samples = []   # 실제로 보이는 점들
            occluded_count = 0     # 가려진 점 개수
            visibility_results = {}
            
            if self.feature_analyzer:
                tf_lut = self._get_current_tf_lut(new_nodes)
                camera_pos = renderer.renderer.GetActiveCamera().GetPosition()
                
                for sample in grid_samples:
                    idx = sample['idx']
                    # Ray-casting으로 진짜 보이는지 확인
                    is_visible, acc_opacity  = self.feature_analyzer.check_point_visibility(
                        self.initial_3d_points[idx], 
                        camera_pos, 
                        tf_lut,
                        opacity_threshold=0.95
                    )
                    visibility_results[idx] = (is_visible, acc_opacity)
                    if is_visible:
                        visible_samples.append(sample)
                    else:
                        occluded_count += 1
            else:
                # Analyzer 없으면 다 보인다고 가정 (테스트용)
                visible_samples = grid_samples

            # 가려진 비율 계산
            total_samples = len(grid_samples)
            vis_ratio = len(visible_samples) / total_samples if total_samples > 0 else 0

            # --- 5. [수정된 로직] 상황별 Loss 계산 ---
            
            # [Case A] 대부분 가려짐 (하얀 벽이 가리고 있을 수도 있음)
            # -> 픽셀 밝기 절대 보지 말고, 무조건 "가려짐 벌점"만 부여
            if vis_ratio < 0.3: # 30% 미만 생존 시
                
                # Penalty: 기본 5점 + 가려진 비율만큼 추가 + (너무 투명해서 안보이는 경우 대비)
                occlusion_penalty = 5.0 + (1.0 - vis_ratio) * 5.0
                
                # (옵션) 만약 전체적으로 너무 투명해서 안 보이는 거라면 Opacity를 올리도록 유도
                if avg_opacity < 0.1: 
                    occlusion_penalty += (0.1 - avg_opacity) * 10.0

                print(f"👻 Mostly Occluded ({len(visible_samples)}/{total_samples}). Penalty: {occlusion_penalty:.4f}")
                return occlusion_penalty

            # [Case B] 어느 정도 보임 (타겟 물체가 드러남)
            # -> 이제 "보이는 점들"에 대해서만 밝기(Intensity)와 모양(SAM)을 최적화
            else:
                # 1) Full Mask (전체 포인트)
                full_pts_2d = [s['pt'] for s in grid_samples]
                full_input_points = [list(pt) for pt in full_pts_2d]
                full_input_labels = [1] * len(full_input_points)
                full_mask = self.sam.predict(image_path, full_input_points, full_input_labels)
                
                # 2) Visible Mask (보이는 포인트만)
                visible_pts_2d = [s['pt'] for s in visible_samples]
                visible_input_points = [list(pt) for pt in visible_pts_2d]
                visible_input_labels = [1] * len(visible_input_points)
                visible_mask = self.sam.predict(image_path, visible_input_points, visible_input_labels)
                
                if full_mask is None or visible_mask is None:
                    return 5.0

                # ⭐ Save iteration results
                self.save_iteration_results(
                    image_path=image_path,
                    full_mask=full_mask,
                    visible_mask=visible_mask,
                    new_nodes=new_nodes,
                    visible_samples=visible_samples,
                    all_samples=grid_samples
                )

                # ⭐ Save masks to resources/optimization_images
                if not hasattr(self, 'nelder_mead_iteration'):
                    self.nelder_mead_iteration = 0
                self.nelder_mead_iteration += 1
                
                full_mask_img = PIL.Image.fromarray((full_mask * 255).astype(np.uint8))
                visible_mask_img = PIL.Image.fromarray((visible_mask * 255).astype(np.uint8))
                
                full_mask_img.save(os.path.join(self.save_dir, f"full_mask_iter_{self.nelder_mead_iteration:03d}.png"))
                visible_mask_img.save(os.path.join(self.save_dir, f"visible_mask_iter_{self.nelder_mead_iteration:03d}.png"))


                # 3) Mask Difference Loss
                mask_diff = np.logical_xor(full_mask, visible_mask).astype(float)
                mask_diff_loss = np.mean(mask_diff)
                
                # ⭐ Early Stopping: mask_diff가 충분히 작으면 종료
                if mask_diff_loss < 0.001:  # 0.1% 미만 차이
                    self.converged = True
                    print(f"✅ Converged! MaskDiff={mask_diff_loss:.4f} < 0.001")
                    return mask_diff_loss * 10.0  # opacity_penalty 없이 리턴
                
                # 4) Visibility-weighted Opacity Penalty
                opacity_penalty = 0.0
                for sample in grid_samples:
                    is_visible, acc_opacity = visibility_results[sample['idx']]  # ⭐ 재사용
                    if not is_visible:
                        opacity_penalty += acc_opacity * 0.5
                
                opacity_penalty /= len(grid_samples)
                
                total_loss = mask_diff_loss * 10.0 + opacity_penalty
                
                print(f"📉 Loss: {total_loss:.4f} (MaskDiff={mask_diff_loss:.4f}, OpacityPenalty={opacity_penalty:.4f})")
                return total_loss

        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()
            return 10.0

    def set_rendered_image(self, path):
        """메인 스레드가 렌더링 완료 후 호출하는 함수"""
        self.sync_mutex.lock()
        self.latest_image_path = path
        self.sync_condition.wakeAll() # 워커 스레드 깨우기
        self.sync_mutex.unlock()


    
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

        minimum_area_loss = mask_area_ratio  # 단순히 면적 비율만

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
    
    def _get_current_tf_lut(self, tf_nodes):
        """TF 노드로부터 Opacity LUT (256) 생성"""
        lut = np.zeros(256, dtype=np.float32)
        
        sorted_nodes = sorted(tf_nodes, key=lambda x: x[0])
        
        for i in range(256):
            intensity = i / 255.0
            
            # 선형 보간
            if intensity <= sorted_nodes[0][0]:
                alpha = sorted_nodes[0][4]
            elif intensity >= sorted_nodes[-1][0]:
                alpha = sorted_nodes[-1][4]
            else:
                for j in range(len(sorted_nodes) - 1):
                    if sorted_nodes[j][0] <= intensity <= sorted_nodes[j+1][0]:
                        t = (intensity - sorted_nodes[j][0]) / (sorted_nodes[j+1][0] - sorted_nodes[j][0])
                        alpha = sorted_nodes[j][4] * (1-t) + sorted_nodes[j+1][4] * t
                        break
            
            lut[i] = alpha
        
        return lut
    
    def _compute_visibility_aware_loss(self, mask, visible_points, invisible_points):
        """
        Visibility를 고려한 Loss 계산
        
        Args:
            mask: Ensemble mask (H, W)
            visible_points: 보이는 점들 (GT)
            invisible_points: 가려진 점들
        """
        from scipy.ndimage import distance_transform_edt, center_of_mass
        
        h, w = mask.shape
        mask_bool = mask.astype(bool)
        
        # 1. Geometric Loss (보이는 점들에 대해서만)
        geo_loss_dict = self._compute_geometric_loss(mask, visible_points)
        geometric_loss = geo_loss_dict['total_loss']
        
        # 2. Invisibility Penalty (가려진 점 비율)
        total_points = len(visible_points) + len(invisible_points)
        if total_points > 0:
            invisibility_ratio = len(invisible_points) / total_points
            invisibility_penalty = invisibility_ratio * 5.0  # 가중치 5.0
        else:
            invisibility_penalty = 0.0
        
        # 3. Expansion Loss (마스크가 안 보이는 점 방향으로 확장되길 유도)
        expansion_loss = 0.0
        if len(invisible_points) > 0 and np.sum(mask_bool) > 0:
            # 안 보이는 점들의 중심
            invisible_points_arr = np.array(invisible_points)
            invisible_center = invisible_points_arr.mean(axis=0)  # (x, y)
            
            # 마스크 중심
            mask_center = center_of_mass(mask_bool)  # (y, x) 주의!
            mask_center = np.array([mask_center[1], mask_center[0]])  # (x, y)로 변환
            
            # 거리 계산 (정규화)
            diagonal = np.sqrt(h**2 + w**2)
            distance = np.linalg.norm(mask_center - invisible_center)
            expansion_loss = (distance / diagonal) * 2.0  # 가중치 2.0
        
        # Total Loss
        total_loss = geometric_loss + invisibility_penalty + expansion_loss
        
        return {
            'total_loss': total_loss,
            'geometric_loss': geometric_loss,
            'invisibility_penalty': invisibility_penalty,
            'expansion_loss': expansion_loss
        }
    
    def project_3d_to_current_view_with_indices(self, points_3d, renderer):
        """
        3D points를 현재 view로 투영 (원본 인덱스 포함)
        
        Returns:
            List of (original_index, (x, y))
        """
        import vtk
        
        vtk_renderer = renderer.renderer
        render_window = renderer.vtk_widget.GetRenderWindow()
        width, height = render_window.GetSize()
        
        coordinate = vtk.vtkCoordinate()
        coordinate.SetCoordinateSystemToWorld()
        
        results = []
        
        for i, point_3d in enumerate(points_3d):
            coordinate.SetValue(point_3d[0], point_3d[1], point_3d[2])
            display_pos = coordinate.GetComputedDisplayValue(vtk_renderer)
            
            x_pixel = int(display_pos[0])
            y_pixel = int(height - display_pos[1] - 1)
            
            # 화면 범위 체크
            if 0 <= x_pixel < width and 0 <= y_pixel < height:
                results.append((i, (x_pixel, y_pixel)))
        
        return results