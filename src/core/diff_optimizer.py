"""
Differentiable Optimizer for Transfer Function

Integrates:
- DifferentiableVolumeRenderer (PyTorch rendering)
- DifferentiableTF (learnable transfer function)
- Full vs Visible Mask comparison (from support_optimization.py)

Key Design:
- Uses PyTorch optimizer (Adam) instead of Nelder-Mead
- Renders with PyTorch for gradient computation
- Compares SAM masks from full points vs visible-only points
- Returns optimized TF nodes compatible with VTK
"""
import os
import shutil
import tempfile
import traceback
import numpy as np
import torch
from PIL import Image
from datetime import datetime
import matplotlib
matplotlib.use('Agg')  # ⭐ GUI 없이 파일만 저장
import matplotlib.pyplot as plt
try:
    # Relative import (when used as module)
    from .diff_renderer import DifferentiableVolumeRenderer
    from .diff_transfer_function import DifferentiableTF
except ImportError:
    # Absolute import (when run as script)
    from diff_renderer import DifferentiableVolumeRenderer
    from diff_transfer_function import DifferentiableTF


class DiffOptimizer:
    """
    PyTorch-based Transfer Function Optimizer
    
    Workflow:
    1. Render with PyTorch (differentiable)
    2. Project 3D points to 2D using PyTorch camera
    3. Sample representative points using Grid sampling
    4. Classify points into visible/occluded
    5. Generate two SAM masks (full vs visible-only)
    6. Calculate mask difference loss (XOR)
    7. Backpropagate to TF parameters
    8. Update TF with Adam
    """
    
    def __init__(self, volume_data, spacing, initial_nodes, camera_info, 
                 sam_wrapper, projection_points_3d, device='cuda', feature_analyzer=None, use_vtk_rendering=True,  vtk_resolution=None): 
        """
        Args:
            volume_data: numpy array (X, Y, Z)
            spacing: tuple (sx, sy, sz)
            initial_nodes: list of [intensity, R, G, B, A]
            camera_info: dict with camera parameters
            sam_wrapper: SAM model wrapper for mask prediction
            projection_points_3d: list/array of 3D world coordinates [(x, y, z), ...]
            device: 'cuda' or 'cpu'
            feature_analyzer: (optional) VolumeFeatureAnalyzer for visibility ray-casting
        """
        self.device = device
        self.sam_wrapper = sam_wrapper
        self.feature_analyzer = feature_analyzer
        self.use_vtk_rendering = use_vtk_rendering
        self.camera_info = camera_info  # ⭐ 저장 (projection용)

        # ⭐⭐⭐ VTK 해상도 저장 ⭐⭐⭐
        if use_vtk_rendering:
            if vtk_resolution is None:
                raise ValueError("vtk_resolution is required when use_vtk_rendering=True")
            self.vtk_resolution = vtk_resolution  # (width, height)
            print(f"📐 VTK resolution: {vtk_resolution[0]}x{vtk_resolution[1]}")
        else:
            self.vtk_resolution = None

        # ⭐ Store 3D points as torch tensor
        self.points_3d = torch.tensor(projection_points_3d, dtype=torch.float32, device=device)
        
        # Create differentiable components
        volume_range = (volume_data.min(), volume_data.max())
        self.tf = DifferentiableTF(
            initial_nodes, 
            volume_range=volume_range,
            num_bins=128,  # 고정값 (나중에 파라미터로 받을 수 있음) bin 값
            device=device
        )

        self.renderer = DifferentiableVolumeRenderer(
            volume_data=volume_data,
            spacing=spacing,
            resolution=256,
            num_samples=128,
            device=device
        )

        self.renderer.set_camera(camera_info)
        
        # ⭐ VTK 렌더링 이미지 저장용
        self.external_image_path = None
        self.external_image_ready = False

        # PyTorch optimizer (Adam is stable and fast)
        self.optimizer = torch.optim.Adam(
            self.tf.parameters(),
            lr=0.05,
            betas=(0.9, 0.999)
        )
        
        # Temp directory for rendered images
        self.temp_dir = tempfile.mkdtemp(prefix='diffdvr_')
        
        # Statistics
        self.iteration = 0
        self.best_loss = float('inf')
        self.best_nodes = initial_nodes
        self.converged = False
        self.consecutive_converged = 0
        self.initial_opacity_lut = self.tf.opacity_lut.detach().clone()
        
        # ⭐ Mask storage for result saving
        self.last_full_mask = None
        self.last_visible_mask = None
        self.last_visible_samples = []
        self.last_grid_samples = []

        print(f"✅ DiffOptimizer initialized:")
        print(f"   Device: {device}")
        print(f"   3D Points: {len(projection_points_3d)}")
        print(f"   Rendering resolution: 256x256")
        print(f"   Temp dir: {self.temp_dir}")
    
    def set_external_image(self, image_path):
        """
        ⭐ VTK에서 렌더링한 고해상도 이미지를 외부에서 주입
        
        Args:
            image_path: VTK가 렌더링한 이미지 경로 (512x512 이상)
        """
        self.external_image_path = image_path
        self.external_image_ready = True
        print(f"📷 External VTK image set: {image_path}")

    def _project_points_to_2d(self, points_3d):
        """
        Project 3D world coordinates to 2D screen coordinates
        using PyTorch renderer's camera parameters
        
        Args:
            points_3d: torch.Tensor (N, 3) in world coordinates
        
        Returns:
            projection_results: list of (original_idx, (px, py))
        """
        # Get camera matrices from renderer
        view_matrix = self.renderer.view_matrix  # (4, 4)
        proj_matrix = self.renderer.proj_matrix  # (4, 4)
        
        # Homogeneous coordinates
        N = points_3d.shape[0]
        points_hom = torch.cat([
            points_3d, 
            torch.ones(N, 1, device=self.device)
        ], dim=1)  # (N, 4)
        
        # View transform
        points_view = points_hom @ view_matrix.T  # (N, 4)
        
        # Projection transform
        points_clip = points_view @ proj_matrix.T  # (N, 4)
        
        # Perspective division
        points_ndc = points_clip[:, :3] / points_clip[:, 3:4]  # (N, 3)
        
        # ⭐⭐⭐ NDC to screen space - VTK 해상도 사용 ⭐⭐⭐
        if self.use_vtk_rendering and self.vtk_resolution is not None:
            # VTK 렌더링 사용 시: VTK 해상도에 맞춤
            resolution_w, resolution_h = self.vtk_resolution
            screen_x = (points_ndc[:, 0] + 1.0) * 0.5 * resolution_w
            screen_y = (1.0 - points_ndc[:, 1]) * 0.5 * resolution_h  # Flip Y
            resolution = max(resolution_w, resolution_h)  # Bounds check용
        else:
            # PyTorch 렌더링 사용 시: PyTorch 해상도에 맞춤
            resolution = self.renderer.resolution
            screen_x = (points_ndc[:, 0] + 1.0) * 0.5 * resolution
            screen_y = (1.0 - points_ndc[:, 1]) * 0.5 * resolution
            resolution_w = resolution_h = resolution
        
        # Convert to list with original indices (like support_optimization.py)
        projection_results = []
        for i, (x, y) in enumerate(zip(screen_x, screen_y)):
            px, py = x.item(), y.item()
            # Screen bounds check
            if 0 <= px < resolution_w and 0 <= py < resolution_h:
                projection_results.append((i, (int(px), int(py))))
        
        return projection_results
    
    def sample_grid_representative_points(self, projection_results, grid_size=4):
        """
        ⭐ Grid 기반 샘플링 (support_optimization.py와 동일)
        투영된 점들의 Bounding Box를 기준으로 Grid를 나누고, 
        각 Grid 격자점(Node)에서 가장 가까운 '실제 투영된 점'을 선택합니다.
        
        Args:
            projection_results: list of (original_idx, (x, y))
            grid_size: 4 -> 4x4 grid (최대 16개 포인트)
            
        Returns:
            list of dict: [{'idx': original_3d_idx, 'pt': (x, y)}, ...]
        """
        if not projection_results:
            return []

        # 좌표 추출
        coords = np.array([p[1] for p in projection_results])  # (N, 2)
        original_indices = np.array([p[0] for p in projection_results])
        
        min_x, min_y = coords.min(axis=0)
        max_x, max_y = coords.max(axis=0)
        
        # Grid 생성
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
                
                sampled_candidates.append({
                    'idx': int(real_idx),   # 3D 좌표 조회를 위한 인덱스
                    'pt': real_pt           # 2D SAM 입력을 위한 좌표 (x, y)
                })
        
        # 중복 제거
        unique_samples = []
        seen_indices = set()
        for cand in sampled_candidates:
            if cand['idx'] not in seen_indices:
                seen_indices.add(cand['idx'])
                unique_samples.append(cand)
                
        return unique_samples
    
    def optimize_step(self):
        """
        Single optimization step
        
        Returns:
            dict with:
                - 'loss': float
                - 'nodes': list of current TF nodes
                - 'image_path': path to rendered image
                - 'converged': bool
        """
        self.optimizer.zero_grad()
        
        # ⭐⭐⭐ [핵심 변경] VTK 렌더링 사용 여부에 따라 분기 ⭐⭐⭐
        if self.use_vtk_rendering:
            # VTK 렌더링 이미지 대기
            if not self.external_image_ready:
                print("⚠️ Waiting for external VTK rendering...")
                return {
                    'loss': 0.0,
                    'nodes': self.tf.to_nodes_direct(),
                    'image_path': None,
                    'iteration': self.iteration,
                    'converged': False,
                    'waiting_for_render': True  # ⭐ 대기 플래그
                }
            
            # ⭐ VTK 이미지를 SAM에 사용
            image_path = self.external_image_path
            self.external_image_ready = False  # 소비 완료
            
            # ⭐ Gradient 계산을 위한 proxy tensor (PyTorch 저해상도 렌더링)
            # SAM은 VTK 이미지 사용, Backprop은 PyTorch 렌더링 사용
            image_tensor = self.renderer.render(self.tf)  # (256, 256, 3)

            # ⭐ DEBUG: PyTorch 렌더링 이미지도 저장해서 비교
            pytorch_save_dir = "./resources/Rendered_Image_pytorch"
            os.makedirs(pytorch_save_dir, exist_ok=True)
            pytorch_image_np = (image_tensor.detach().cpu().numpy() * 255).astype(np.uint8)
            pytorch_image_path = os.path.join(pytorch_save_dir, f"pytorch_render_{self.iteration:03d}.png")
            Image.fromarray(pytorch_image_np).save(pytorch_image_path)
            print(f"   🔷 PyTorch render saved: {pytorch_image_path}")

            # ⭐ TF 변화 시각화 저장
            tf_save_dir = "./resources/TF_graphs"
            os.makedirs(tf_save_dir, exist_ok=True)
            
            opacity_np = self.tf.opacity_lut.detach().cpu().numpy()
            color_np = self.tf.color_lut.detach().cpu().numpy()  # (256, 3)
            initial_opacity_np = self.initial_opacity_lut.cpu().numpy()

            # ⭐ Dynamic bin size
            num_bins = self.tf.num_bins
            
            fig, ax = plt.subplots(figsize=(10, 4))
            
            # 초기 TF (회색 점선)
            ax.plot(range(num_bins), initial_opacity_np, 'k--', linewidth=1, label='Initial', alpha=0.3)
            
            # 현재 TF (색상 막대로 표시)
            for i in range(num_bins):
                color = color_np[i]  # RGB (0~1)
                ax.bar(i, opacity_np[i], width=1, color=color, alpha=0.8)
            
            # ⭐ Dynamic labels based on actual volume range
            ax.set_xlabel(f'Bin Index (Volume range: [{self.tf.volume_min:.0f}, {self.tf.volume_max:.0f}])')
            ax.set_ylabel('Opacity (0-1)')
            ax.set_title(f'Transfer Function - Iteration {self.iteration}')
            ax.set_ylim(0, 1)
            ax.set_xlim(0, num_bins - 1)
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            
            tf_graph_path = os.path.join(tf_save_dir, f"tf_iter_{self.iteration:03d}.png")
            plt.savefig(tf_graph_path, dpi=100)
            plt.close()
            
            print(f"   📊 TF graph saved: {tf_graph_path}")
            
            
        else:
            # PyTorch 렌더링만 사용 (기존 방식)
            image_tensor = self.renderer.render(self.tf)  # (256, 256, 3)
            image_path = self._save_image(image_tensor)
        
        # 3. Calculate loss (full vs visible mask comparison)
        loss_value, loss_tensor = self._calculate_loss(image_tensor, image_path)
        
        # 4. Backpropagation (automatic gradient!)
        if loss_tensor.requires_grad:
            loss_tensor.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(self.tf.parameters(), max_norm=1.0)
            
            # Update TF parameters
            self.optimizer.step()
            
            # Constrain opacity to valid range [0, 1]
            self.tf.set_opacity_constraint(min_opacity=0.0, max_opacity=1.0)
        
        # 5. Update statistics
        self.iteration += 1
        if loss_value < self.best_loss:
            self.best_loss = loss_value
            self.best_nodes = self.tf.to_nodes_direct()
        
        # 6. Return current state
        current_nodes = self.tf.to_nodes_direct()
        
        return {
            'loss': loss_value,
            'nodes': current_nodes,
            'image_path': image_path,
            'iteration': self.iteration,
            'converged': self.converged
        }
    
    def _save_image(self, image_tensor):
        """
        Save PyTorch tensor as PNG image
        
        Args:
            image_tensor: (H, W, 3) torch tensor in [0, 1]
        
        Returns:
            str: path to saved image
        """
        # Convert to numpy
        image_np = (image_tensor.detach().cpu().numpy() * 255).astype(np.uint8)
        
        # Save
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        image_path = os.path.join(self.temp_dir, f"render_{timestamp}.png")
        
        Image.fromarray(image_np).save(image_path)
        
        return image_path
    
    def _calculate_loss(self, image_tensor, image_path):
        """
        Differentiable loss calculation
        
        전략:
        1. 3D points를 2D로 projection
        2. Grid sampling으로 대표점 선택
        3. 각 점에 대해 differentiable visibility check
        4. 가려진 점들(occluded)의 visibility opacity를 loss로 사용
        
        핵심: 
        - visible points로 만든 SAM mask와 full points로 만든 SAM mask가 같아지는 것이 목표
        - 가려진 점들의 accumulated_opacity를 낮추면 → 그 점들이 보이게 됨 → mask 일치
        
        Args:
            image_tensor: (H, W, 3) torch tensor (for gradient flow)
            image_path: path to saved image (for SAM)
        
        Returns:
            loss_value: float (for logging)
            loss_tensor: torch.Tensor (for backprop)
        """
        # ─────────────────────────────────────────────────────────────
        # 1. Project 3D points to 2D
        # ─────────────────────────────────────────────────────────────
        projection_results = self._project_points_to_2d(self.points_3d)
        
        if not projection_results:
            print("   ⚠️ No points projected to screen!")
            loss_tensor = torch.tensor(10.0, device=self.device, requires_grad=True)
            return 10.0, loss_tensor
        
        # ─────────────────────────────────────────────────────────────
        # 2. Grid Sampling (대표점 선택)
        # ─────────────────────────────────────────────────────────────
        grid_samples = self.sample_grid_representative_points(
            projection_results, grid_size=4
        )
        
        if not grid_samples:
            print("   ⚠️ No grid samples!")
            loss_tensor = torch.tensor(10.0, device=self.device, requires_grad=True)
            return 10.0, loss_tensor
        
        print(f"   📍 Grid sampled {len(grid_samples)} representative points")
        
        # ─────────────────────────────────────────────────────────────
        # 3. Differentiable Visibility Check (PyTorch!)
        # ─────────────────────────────────────────────────────────────
        visibility_opacities = []  # differentiable tensors
        visibility_flags = []      # bool flags
        
        for sample in grid_samples:
            idx = sample['idx']
            point_3d = self.points_3d[idx]  # torch.Tensor
            
            # ⭐ PyTorch 기반 visibility check
            acc_opacity, is_visible = self.renderer.check_visibility(
                point_3d, self.tf, opacity_threshold=0.99
            )
            
            visibility_opacities.append(acc_opacity)
            visibility_flags.append(is_visible)
        
        visible_count = sum(visibility_flags)
        total_count = len(visibility_flags)
        vis_ratio = visible_count / total_count if total_count > 0 else 0
        
        print(f"   👁️ Visibility: {visible_count}/{total_count} ({vis_ratio:.1%})")
        
        # ─────────────────────────────────────────────────────────────
        # 4. 가려진 점들(occluded)의 opacity 수집
        # ─────────────────────────────────────────────────────────────
        occluded_opacities = []
        for opacity, is_vis in zip(visibility_opacities, visibility_flags):
            if not is_vis:
                occluded_opacities.append(opacity)
        
        # ─────────────────────────────────────────────────────────────
        # 5. Loss 계산
        # ─────────────────────────────────────────────────────────────
        
        # Case A: 모든 점이 보임 → 수렴!
        if len(occluded_opacities) == 0:
            self.converged = True
            print(f"   ✅ Converged! All points visible.")
            loss_tensor = torch.tensor(0.001, device=self.device, requires_grad=True)
            return 0.001, loss_tensor
        
        # Case B: 가려진 점들이 있음 → 그 점들의 opacity를 줄여야 함
        # ⭐ 핵심 Loss: 가려진 점들의 accumulated opacity
        occluded_opacities_tensor = torch.stack(occluded_opacities)
        
        # Mean으로 하면 가려진 점 개수에 무관하게 일정한 scale
        occlusion_loss = occluded_opacities_tensor.mean()
        
        # ─────────────────────────────────────────────────────────────
        # 6. (Optional) SAM mask로 검증 및 디버깅
        # ─────────────────────────────────────────────────────────────
        mask_diff_ratio = 0.0
        try:
            # Full mask (모든 점)
            full_pts_2d = [s['pt'] for s in grid_samples]
            full_input_points = [list(pt) for pt in full_pts_2d]
            full_input_labels = [1] * len(full_input_points)
            full_mask = self.sam_wrapper.predict(image_path, full_input_points, full_input_labels)
            
            # Visible mask (보이는 점들만)
            visible_pts_2d = [s['pt'] for s, flag in zip(grid_samples, visibility_flags) if flag]
            
            if len(visible_pts_2d) > 0 and full_mask is not None:
                visible_input_points = [list(pt) for pt in visible_pts_2d]
                visible_input_labels = [1] * len(visible_input_points)
                visible_mask = self.sam_wrapper.predict(image_path, visible_input_points, visible_input_labels)
                
                # ⭐ Store masks and samples for result saving
                self.last_full_mask = full_mask
                self.last_visible_mask = visible_mask
                self.last_visible_samples = [s for s, flag in zip(grid_samples, visibility_flags) if flag]
                self.last_grid_samples = grid_samples

                if visible_mask is not None:
                    # Mask diff 계산 (디버깅/로깅용)
                    mask_diff = np.logical_xor(full_mask, visible_mask).astype(float)
                    mask_diff_ratio = np.mean(mask_diff)
                    
                    # Convergence check (mask 기준)
                    if mask_diff_ratio < 0.01 and vis_ratio > 0.9:
                        self.converged = True
                        print(f"   ✅ Converged! MaskDiff={mask_diff_ratio:.4f}")
                    
                    # Debug: Save masks
                    if self.iteration % 5 == 0:
                        debug_dir = os.path.join(self.temp_dir, "masks")
                        os.makedirs(debug_dir, exist_ok=True)
                        Image.fromarray((full_mask * 255).astype(np.uint8)).save(
                            os.path.join(debug_dir, f"full_mask_{self.iteration}.png")
                        )
                        Image.fromarray((visible_mask * 255).astype(np.uint8)).save(
                            os.path.join(debug_dir, f"visible_mask_{self.iteration}.png")
                        )
                        
        except Exception as e:
            print(f"   ⚠️ SAM prediction failed (non-critical): {e}")
        
        # ─────────────────────────────────────────────────────────────
        # 7. Final Loss
        # ─────────────────────────────────────────────────────────────
        initial_opacity = self.initial_opacity_lut
        current_opacity = self.tf.opacity_lut

        # ⭐ 1. Initial opacity 기반 weight (원본 보호)
        initial_weights = torch.ones_like(initial_opacity)
        initial_weights[initial_opacity > 0.7] = 0.2   # 높았던 것 → 자유롭게 감소
        initial_weights[(initial_opacity >= 0.3) & (initial_opacity <= 0.7)] = 1.0  # 중간 → 보통 보호
        initial_weights[initial_opacity < 0.3] = 5.0   # 낮았던 것 → 강력 보호

        # ⭐ 2. Current opacity 기반 weight (하한선 보호)
        current_weights = torch.ones_like(current_opacity)
        current_weights[current_opacity > 0.7] = 0.2   # 여전히 높으면 → 더 줄여도 OK
        current_weights[(current_opacity >= 0.3) & (current_opacity <= 0.7)] = 1.0  # 중간 → 보호
        current_weights[current_opacity < 0.3] = 5.0   # 낮아졌으면 → 더 이상 NO!

        # ⭐ 3. 두 weight의 maximum (더 보호적인 쪽 선택)
        opacity_weights = torch.maximum(initial_weights, current_weights)


        # Weighted regularization
        regularization_loss = (
            ((current_opacity - initial_opacity).pow(2) * opacity_weights).mean()
        )        
        opacity_diff = self.tf.opacity_lut[1:] - self.tf.opacity_lut[:-1]
        smoothness_loss = (opacity_diff ** 2).mean()

        sam_feedback_weight = 1.0 + mask_diff_ratio * 50.0


        base_occlusion_weight = 50.0
        regularization_weight = 30.0
        smoothness_weight = 50.0

        adaptive_occlusion_weight = base_occlusion_weight * sam_feedback_weight


        loss_tensor = occlusion_loss * adaptive_occlusion_weight + regularization_loss * regularization_weight + smoothness_loss * smoothness_weight
        loss_value = loss_tensor.item()
        
        print(f"   Loss: {loss_value:.4f}")
        print(f"      - Occlusion: {occlusion_loss.item():.4f} (weight: {adaptive_occlusion_weight:.2f})")
        print(f"      - Regularization: {regularization_loss.item():.4f}")
        print(f"      - Smoothness: {smoothness_loss.item():.4f}")
        print(f"      - SAM feedback: mask_diff={mask_diff_ratio:.3f} → weight_multiplier={sam_feedback_weight:.2f}")

        return loss_value, loss_tensor


    def _get_current_tf_lut(self, tf_nodes):
        """TF 노드로부터 Opacity LUT (256) 생성 (support_optimization.py와 동일)"""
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
    
    def _get_camera_position(self):
        """Extract camera position from PyTorch renderer"""
        # Camera position은 view matrix의 inverse로부터 추출 가능
        # 간단히: renderer 초기화 시 받은 camera_info 사용
        # 또는 view_matrix를 역변환
        view_matrix_np = self.renderer.view_matrix.cpu().numpy()
        view_matrix_inv = np.linalg.inv(view_matrix_np)
        camera_pos = view_matrix_inv[:3, 3]
        return camera_pos
    
    def optimize(self, num_iterations=50, callback=None):
        """
        Run full optimization
        
        Args:
            num_iterations: number of optimization steps
            callback: function(result_dict) called after each step
        
        Returns:
            final_nodes: list of optimized TF nodes
        """
        print(f"\n🚀 Starting optimization ({num_iterations} iterations)...")
        
        consecutive_converged = 0
        
        for i in range(num_iterations):
            result = self.optimize_step()
            
            print(f"Iteration {i+1}/{num_iterations}: Loss={result['loss']:.4f}")
            
            # Call callback (for GUI updates)
            if callback is not None:
                callback(result)
            
            # Early stopping if converged (3번 연속)
            if self.converged:
                consecutive_converged += 1
                if consecutive_converged >= 3:
                    print(f"\n✅ Early stopping: converged for {consecutive_converged} consecutive iterations")
                    break
            else:
                consecutive_converged = 0
        
        print(f"\n✅ Optimization complete!")
        print(f"   Best loss: {self.best_loss:.4f}")
        print(f"   Final nodes: {len(self.best_nodes)} control points")
        
        return self.best_nodes
    
    def get_current_nodes(self):
        """Get current TF nodes"""
        return self.tf.to_nodes_direct()
    
    def get_best_nodes(self):
        """Get best TF nodes seen so far"""
        return self.best_nodes
    


# ============================================================
# Testing
# ============================================================

def test_optimizer():
    """Test the optimizer with dummy data"""
    print("Testing DiffOptimizer...")
    
    # Create test volume
    size = 64
    volume = np.random.rand(size, size, size).astype(np.float32)
    
    # Test nodes
    initial_nodes = [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.5, 1.0, 0.0, 0.0, 0.3],
        [1.0, 1.0, 1.0, 1.0, 1.0]
    ]
    
    # Camera
    camera_info = {
        'position': (100.0, 100.0, 100.0),
        'focal_point': (32.0, 32.0, 32.0),
        'view_up': (0.0, 0.0, 1.0),
        'view_angle': 30.0
    }
    
    # Dummy SAM wrapper
    class DummySAM:
        def predict(self, image_path, points, labels):
            # Return dummy mask
            return np.ones((256, 256), dtype=bool)
    
    # ⭐ Dummy 3D projection points (world coordinates)
    projection_points_3d = [
        [32.0, 32.0, 32.0],
        [40.0, 40.0, 40.0],
        [25.0, 35.0, 30.0]
    ]
    
    # Create optimizer
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    optimizer = DiffOptimizer(
        volume_data=volume,
        spacing=(1.0, 1.0, 1.0),
        initial_nodes=initial_nodes,
        camera_info=camera_info,
        sam_wrapper=DummySAM(),
        projection_points_3d=projection_points_3d,
        device=device
    )
    
    # Run a few steps
    print("\nRunning 3 test iterations...")
    for i in range(3):
        result = optimizer.optimize_step()
        print(f"  Step {i+1}: Loss={result['loss']:.4f}")
    
    # Get final nodes
    final_nodes = optimizer.get_current_nodes()
    print(f"\n✅ Final nodes: {len(final_nodes)} control points")

    
    print("\n🎉 Test passed!")


if __name__ == "__main__":
    test_optimizer()