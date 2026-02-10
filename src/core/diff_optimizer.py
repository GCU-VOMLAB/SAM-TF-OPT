"""
Differentiable Optimizer for Transfer Function

Integrates:
- DifferentiableVolumeRenderer (PyTorch rendering)
- DifferentiableTF (learnable transfer function)
- Full vs Visible Mask comparison

Key Design:
- Uses PyTorch optimizer (Adam) instead of Nelder-Mead
- Renders with PyTorch for gradient computation
- Compares SAM masks from full points vs visible-only points
- Returns optimized TF nodes compatible with VTK
"""

import os
import tempfile
import numpy as np
import torch
from PIL import Image
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    from src.core.diff_renderer import DifferentiableVolumeRenderer
    from src.core.diff_transfer_function import DifferentiableTF
    from src.core.utils.common import sample_grid_representative_points
except ImportError:
    from diff_renderer import DifferentiableVolumeRenderer
    from diff_transfer_function import DifferentiableTF
    try:
        from utils.common import sample_grid_representative_points
    except ImportError:
        # Fallback: inline definition
        def sample_grid_representative_points(projection_results, grid_size=4):
            if not projection_results:
                return []
            coords = np.array([p[1] for p in projection_results])
            original_indices = np.array([p[0] for p in projection_results])
            min_x, min_y = coords.min(axis=0)
            max_x, max_y = coords.max(axis=0)
            x_grid = np.linspace(min_x, max_x, grid_size)
            y_grid = np.linspace(min_y, max_y, grid_size)
            sampled_candidates = []
            for gx in x_grid:
                for gy in y_grid:
                    grid_point = np.array([gx, gy])
                    dists = np.linalg.norm(coords - grid_point, axis=1)
                    nearest_idx_in_arr = np.argmin(dists)
                    real_idx = original_indices[nearest_idx_in_arr]
                    real_pt = tuple(coords[nearest_idx_in_arr])
                    sampled_candidates.append({'idx': int(real_idx), 'pt': real_pt})
            unique_samples = []
            seen_indices = set()
            for cand in sampled_candidates:
                if cand['idx'] not in seen_indices:
                    seen_indices.add(cand['idx'])
                    unique_samples.append(cand)
            return unique_samples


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
                 sam_wrapper, projection_points_3d, device='cuda', 
                 feature_analyzer=None, use_vtk_rendering=True, vtk_resolution=None,
                 target_range=None, initial_ray_directions=None, clipping_ranges=None):  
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
            clipping_ranges: (optional) Clipping ranges for volume rendering
        """

        self.device = device
        self.sam_wrapper = sam_wrapper
        self.feature_analyzer = feature_analyzer
        self.use_vtk_rendering = use_vtk_rendering
        self.camera_info = camera_info
        self.target_range = target_range
        self.clipping_ranges = clipping_ranges

        self.current_sam_weight = 1.0  # 초기 가중치
        
        if initial_ray_directions is not None:
            self.initial_ray_directions = np.array(initial_ray_directions)
        else:
            self.initial_ray_directions = None

        # VTK 해상도 저장
        if use_vtk_rendering:
            if vtk_resolution is None:
                raise ValueError("vtk_resolution is required when use_vtk_rendering=True")
            self.vtk_resolution = vtk_resolution
            print(f"🔍 VTK resolution: {vtk_resolution[0]}x{vtk_resolution[1]}")
        else:
            self.vtk_resolution = None

        # Store 3D points as torch tensor
        self.points_3d = torch.tensor(projection_points_3d, dtype=torch.float32, device=device)
        
        # Create differentiable components
        volume_range = (volume_data.min(), volume_data.max())
        self.tf = DifferentiableTF(
            initial_nodes, 
            volume_range=volume_range,
            num_bins=50,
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
        
        # VTK 렌더링 이미지 저장용
        self.external_image_path = None
        self.external_image_ready = False

        # PyTorch optimizer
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
        self.initial_intensities = None
        self.best_nodes = initial_nodes
        self.converged = False
        self.consecutive_converged = 0
        self.initial_opacity_lut = self.tf.opacity_lut.detach().clone()
        
        # Mask storage for result saving
        self.last_full_mask = None
        self.last_visible_mask = None
        self.last_visible_samples = []
        self.last_grid_samples = []

        print(f"✅ DiffOptimizer initialized:")
        print(f"   Device: {device}")
        print(f"   3D Points: {len(projection_points_3d)}")
        print(f"   Clipping ranges: {self.clipping_ranges}")
        print(f"   Rendering resolution: 256x256")
        print(f"   Temp dir: {self.temp_dir}")
    
    def set_external_image(self, image_path):
        """VTK에서 렌더링한 고해상도 이미지를 외부에서 주입"""
        self.external_image_path = image_path
        self.external_image_ready = True
        print(f"📷 External VTK image set: {image_path}")

    def _project_points_to_2d(self, points_3d):
        """Project 3D world coordinates to 2D screen coordinates"""
        view_matrix = self.renderer.view_matrix
        proj_matrix = self.renderer.proj_matrix
        
        N = points_3d.shape[0]
        points_hom = torch.cat([
            points_3d, 
            torch.ones(N, 1, device=self.device)
        ], dim=1)
        
        points_view = points_hom @ view_matrix.T
        points_clip = points_view @ proj_matrix.T
        points_ndc = points_clip[:, :3] / points_clip[:, 3:4]
        
        # NDC to screen space
        if self.use_vtk_rendering and self.vtk_resolution is not None:
            resolution_w, resolution_h = self.vtk_resolution
            screen_x = (points_ndc[:, 0] + 1.0) * 0.5 * resolution_w
            screen_y = (1.0 - points_ndc[:, 1]) * 0.5 * resolution_h
        else:
            resolution = self.renderer.resolution
            screen_x = (points_ndc[:, 0] + 1.0) * 0.5 * resolution
            screen_y = (1.0 - points_ndc[:, 1]) * 0.5 * resolution
            resolution_w = resolution_h = resolution
        
        projection_results = []
        for i, (x, y) in enumerate(zip(screen_x, screen_y)):
            px, py = x.item(), y.item()
            if 0 <= px < resolution_w and 0 <= py < resolution_h:
                projection_results.append((i, (int(px), int(py))))
        
        return projection_results
    
    def optimize_step(self):
        """Single optimization step"""
        self.optimizer.zero_grad()
        
        # VTK 렌더링 사용 여부에 따라 분기
        if self.use_vtk_rendering:
            if not self.external_image_ready:
                print("⚠️ Waiting for external VTK rendering...")
                return {
                    'loss': 0.0,
                    'nodes': self.tf.to_nodes_direct(),
                    'image_path': None,
                    'iteration': self.iteration,
                    'converged': False,
                    'waiting_for_render': True
                }
            
            image_path = self.external_image_path
            self.external_image_ready = False
            
            # Gradient 계산을 위한 proxy tensor (PyTorch 저해상도 렌더링)
            image_tensor = self.renderer.render(self.tf)

            # DEBUG: PyTorch 렌더링 이미지도 저장
            pytorch_save_dir = "./resources/Rendered_Image_pytorch"
            os.makedirs(pytorch_save_dir, exist_ok=True)
            pytorch_image_np = (image_tensor.detach().cpu().numpy() * 255).astype(np.uint8)
            pytorch_image_path = os.path.join(pytorch_save_dir, f"pytorch_render_{self.iteration:03d}.png")
            Image.fromarray(pytorch_image_np).save(pytorch_image_path)

            # TF 변화 시각화 저장
            self._save_tf_visualization()
            
        else:
            image_tensor = self.renderer.render(self.tf)
            image_path = self._save_image(image_tensor)
        
        # Calculate loss
        loss_value, loss_tensor = self._calculate_loss(image_tensor, image_path)
        
        # Backpropagation
        if loss_tensor.requires_grad:
            loss_tensor.backward()
            torch.nn.utils.clip_grad_norm_(self.tf.parameters(), max_norm=1.0)
            self.optimizer.step()
            self.tf.set_opacity_constraint(min_opacity=0.0, max_opacity=1.0)
        
        # Update statistics
        self.iteration += 1
        if loss_value < self.best_loss:
            self.best_loss = loss_value
            self.best_nodes = self.tf.to_nodes_direct()
        
        current_nodes = self.tf.to_nodes_direct()
        
        return {
            'loss': loss_value,
            'nodes': current_nodes,
            'image_path': image_path,
            'iteration': self.iteration,
            'converged': self.converged
        }
    
    def _save_tf_visualization(self):
        """TF 변화 시각화 저장"""
        tf_save_dir = "./resources/TF_graphs"
        os.makedirs(tf_save_dir, exist_ok=True)
        
        opacity_np = self.tf.opacity_lut.detach().cpu().numpy()
        color_np = self.tf.color_lut.detach().cpu().numpy()
        initial_opacity_np = self.initial_opacity_lut.cpu().numpy()
        num_bins = self.tf.num_bins
        
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(range(num_bins), initial_opacity_np, 'k--', linewidth=1, label='Initial', alpha=0.3)
        
        for i in range(num_bins):
            color = color_np[i]
            ax.bar(i, opacity_np[i], width=1, color=color, alpha=0.8)
        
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
    
    def _save_image(self, image_tensor):
        """Save PyTorch tensor as PNG image"""
        image_np = (image_tensor.detach().cpu().numpy() * 255).astype(np.uint8)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        image_path = os.path.join(self.temp_dir, f"render_{timestamp}.png")
        Image.fromarray(image_np).save(image_path)
        return image_path
    
    def _calculate_loss(self, image_tensor, image_path):
        """Differentiable loss calculation"""
        # 1. Project 3D points to 2D
        projection_results = self._project_points_to_2d(self.points_3d)
        
        if not projection_results:
            print("   ⚠️ No points projected to screen!")
            loss_tensor = torch.tensor(10.0, device=self.device, requires_grad=True)
            return 10.0, loss_tensor
        
        # 2. Grid Sampling
        grid_samples = sample_grid_representative_points(projection_results, grid_size=4)
        
        if not grid_samples:
            print("   ⚠️ No grid samples!")
            loss_tensor = torch.tensor(10.0, device=self.device, requires_grad=True)
            return 10.0, loss_tensor
        
        print(f"   🔍 Grid sampled {len(grid_samples)} representative points")
        
        # 3. Differentiable Visibility Check
        visibility_opacities = []
        visibility_flags = []
        
        for sample in grid_samples:
            idx = sample['idx']
            point_3d = self.points_3d[idx]
            
            initial_ray_dir = None
            point_intensity = None

            if self.initial_ray_directions is not None and idx < len(self.initial_ray_directions):
                initial_ray_dir = self.initial_ray_directions[idx]
                if isinstance(initial_ray_dir, np.ndarray):
                    initial_ray_dir = torch.tensor(initial_ray_dir, dtype=torch.float32, device=self.device)

            if self.initial_intensities is not None and idx < len(self.initial_intensities):
                point_intensity = self.initial_intensities[idx]

            acc_opacity, is_visible = self.renderer.check_visibility(
                point_3d, self.tf, opacity_threshold=0.99,
                initial_ray_direction=initial_ray_dir,
                point_intensity=point_intensity,
                target_range=self.target_range,
                clipping_ranges=self.clipping_ranges
            )
            
            visibility_opacities.append(acc_opacity)
            visibility_flags.append(is_visible)
        
        # Store visibility results
        self.last_visibility_results = {}
        for sample, opacity, is_vis in zip(grid_samples, visibility_opacities, visibility_flags):
            idx = sample['idx']
            opacity_val = opacity.item() if hasattr(opacity, 'item') else float(opacity)
            self.last_visibility_results[idx] = (is_vis, opacity_val)

        visible_count = sum(visibility_flags)
        total_count = len(visibility_flags)
        vis_ratio = visible_count / total_count if total_count > 0 else 0
        
        print(f"   👁️ Visibility: {visible_count}/{total_count} ({vis_ratio:.1%})")
        
        # 4. Collect occluded opacities
        occluded_opacities = []
        for opacity, is_vis in zip(visibility_opacities, visibility_flags):
            if not is_vis:
                occluded_opacities.append(opacity)
        
        # 5. Occlusion Loss 계산
        if len(occluded_opacities) == 0:
            occlusion_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        else:
            occluded_opacities_tensor = torch.stack(occluded_opacities)
            # 단순 평균 대신, 가려진 정도가 심할수록 강한 Gradient를 주도록 수정 가능
            occlusion_loss = occluded_opacities_tensor.mean()
        

        # 6. SAM mask 검증
        mask_diff_ratio = 0.0
        try:
            full_pts_2d = [s['pt'] for s in grid_samples]
            full_input_points = [list(pt) for pt in full_pts_2d]
            full_input_labels = [1] * len(full_input_points)
            full_mask = self.sam_wrapper.predict(image_path, full_input_points, full_input_labels)
            
            visible_pts_2d = [s['pt'] for s, flag in zip(grid_samples, visibility_flags) if flag]
            
            if len(visible_pts_2d) > 0 and full_mask is not None:
                visible_input_points = [list(pt) for pt in visible_pts_2d]
                visible_input_labels = [1] * len(visible_input_points)
                visible_mask = self.sam_wrapper.predict(image_path, visible_input_points, visible_input_labels)
                
                self.last_full_mask = full_mask
                self.last_visible_mask = visible_mask
                self.last_visible_samples = [s for s, flag in zip(grid_samples, visibility_flags) if flag]
                self.last_grid_samples = grid_samples

                if visible_mask is not None:
                    mask_diff = np.logical_xor(full_mask, visible_mask).astype(float)
                    mask_diff_ratio = np.mean(mask_diff)
                    
                    if mask_diff_ratio < 0.001 and vis_ratio > 0.8:
                        self.converged = True
                        print(f"   ✅ Converged! MaskDiff={mask_diff_ratio:.4f}")
                    
                        
        except Exception as e:
            print(f"   ⚠️ SAM prediction failed (non-critical): {e}")
        

        # [NEW] Color Loss 계산 로직
        color_loss = torch.tensor(0.0, device=self.device)
        
        # SAM 마스크(visible_mask)가 존재하고, 유효한 픽셀이 있을 때만 수행
        if self.last_visible_mask is not None and len(self.last_visible_samples) > 0:
            
            # 1. 마스크를 PyTorch 렌더링 해상도(256x256)로 변환 (Resize)
            # image_tensor shape: (H, W, 3) -> (1, 3, H, W) for interpolation
            render_res = self.renderer.resolution
            
            # SAM 마스크는 numpy boolean이므로 tensor로 변환
            mask_tensor = torch.tensor(self.last_visible_mask, dtype=torch.float32, device=self.device)
            mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0) # (1, 1, H_orig, W_orig)
            
            # 렌더링 해상도로 다운샘플링 (Nearest로 해야 마스크 성질 유지)
            mask_resized = torch.nn.functional.interpolate(
                mask_tensor, size=(render_res, render_res), mode='nearest'
            ).squeeze() # (H, W)
            
            # 2. 마스크 영역 내의 렌더링된 픽셀 추출
            # image_tensor는 (H, W, 3)
            mask_bool = mask_resized > 0.5
            masked_pixels = image_tensor[mask_bool] # (N_pixels, 3)
            
            if masked_pixels.shape[0] > 0:
                # --- [옵션 1] Color Variance Loss (내부가 균일한 색상이 되도록) ---
                # 물체는 보통 단색에 가까운 텍스처를 가진다고 가정
                pixel_mean = masked_pixels.mean(dim=0)
                color_variance = ((masked_pixels - pixel_mean) ** 2).mean()
                
                # --- [옵션 2] Target Color Loss (초기 설정한 주요 색상과 비슷해지도록) ---
                # 예: 초기 TF 노드 중 Opacity가 가장 높은 노드의 색상을 타겟으로 설정
                # target_color = self._get_dominant_color_from_tf() 
                # color_diff = ((masked_pixels - target_color) ** 2).mean()
                
                # 여기서는 Variance Loss를 추천합니다 (Target을 몰라도 됨)
                color_loss = color_variance * 10.0 # 가중치는 실험적으로 조정 필요


        # ⭐⭐⭐ [핵심 수정] 가중치 업데이트 안정화 (EMA) ⭐⭐⭐
        # mask_diff_ratio가 0.01만 되어도 가중치가 1.5배가 되는데, 이 변화를 부드럽게 만듭니다.
        target_sam_feedback = 1.0 + mask_diff_ratio * 50.0
        alpha = 0.2  # 업데이트 속도 (0.1 ~ 0.3 추천. 낮을수록 안정적)
        self.current_sam_weight = (1 - alpha) * self.current_sam_weight + alpha * target_sam_feedback

        # 7. Final Loss
        combined_opacity = torch.maximum(self.initial_opacity_lut, self.tf.opacity_lut)

        # 2. Soft 가중치 계산
        # x=0.2 근처에서 가중치가 급격히 변하되, 곡선은 부드럽게 유지
        # k값이 클수록 절벽에 가까워지고, 작을수록 완만해집니다.
        k = 20.0 
        center = 0.25
        low_weight = 0.2
        high_weight = 5.0

        # Sigmoid를 이용한 가중치 보간
        # combined_opacity가 center보다 작으면 high_weight에 가까워지고, 크면 low_weight에 가까워짐
        soft_weights = low_weight + (high_weight - low_weight) * torch.sigmoid(-k * (combined_opacity - center))

        # 3. 최종 Loss 계산
        regularization_loss = ((self.tf.opacity_lut - self.initial_opacity_lut).pow(2) * soft_weights).mean()

        opacity_diff = self.tf.opacity_lut[1:] - self.tf.opacity_lut[:-1]
        smoothness_loss = (opacity_diff ** 2).mean()

        sam_feedback_weight = 1.0 + mask_diff_ratio * 50.0

        base_occlusion_weight = 100.0
        regularization_weight = 120.0
        smoothness_weight = 100.0

        adaptive_occlusion_weight = base_occlusion_weight * self.current_sam_weight
        
        final_occlusion_loss = occlusion_loss * adaptive_occlusion_weight
        final_regularization_loss = regularization_loss * regularization_weight
        final_smoothness_loss = smoothness_loss * smoothness_weight

        loss_tensor = (final_occlusion_loss + 
                        final_regularization_loss + 
                        final_smoothness_loss +
                        color_loss)
        loss_value = loss_tensor.item()
        
        print(f"   Loss: {loss_value:.4f}")
        print(f"      - Occlusion: {occlusion_loss.item():.4f} (weight: {adaptive_occlusion_weight:.2f})")
        print(f"      - Regularization: {regularization_loss.item():.4f}")
        print(f"      - Smoothness: {smoothness_loss.item():.4f}")
        print(f"      - SAM feedback: mask_diff={mask_diff_ratio:.3f} → weight_multiplier={self.current_sam_weight:.2f}")
        print(f"      - final occlusion loss: {final_occlusion_loss.item():.4f}")
        print(f"      - final regularization loss: {final_regularization_loss.item():.4f}")
        print(f"      - final smoothness loss: {final_smoothness_loss.item():.4f}")
        print(f"      - color loss: {color_loss.item():.4f}")


        if self.converged:
            print(f"   🎯 Converged state - returning minimal loss")
            loss_tensor = loss_tensor * 0.001
            loss_value = loss_tensor.item()

        return loss_value, loss_tensor

    def optimize(self, num_iterations=50, callback=None):
        """Run full optimization"""
        print(f"\n🚀 Starting optimization ({num_iterations} iterations)...")
        
        consecutive_converged = 0
        
        for i in range(num_iterations):
            result = self.optimize_step()
            print(f"Iteration {i + 1}/{num_iterations}: Loss={result['loss']:.4f}")
            
            if callback is not None:
                callback(result)
            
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
