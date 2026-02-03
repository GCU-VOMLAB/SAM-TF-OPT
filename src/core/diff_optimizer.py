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
        self.tf = DifferentiableTF(initial_nodes, device=device)
        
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
            lr=0.001,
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
                    'nodes': self.tf.to_nodes(),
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
            self.best_nodes = self.tf.to_nodes()
        
        # 6. Return current state
        current_nodes = self.tf.to_nodes()
        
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
        Calculate loss using SAM mask difference (full vs visible)
        Based on support_optimization.py logic
        
        Args:
            image_tensor: (H, W, 3) torch tensor
            image_path: path to saved image (for SAM)
        
        Returns:
            loss_value: float (for logging)
            loss_tensor: torch.Tensor (for backprop)
        """
        # ⭐⭐⭐ Load image and check actual resolution ⭐⭐⭐
        image_pil = Image.open(image_path).convert('L')
        actual_w, actual_h = image_pil.size
        
        # VTK 렌더링 사용 시 해상도 검증
        if self.use_vtk_rendering:
            if self.vtk_resolution != (actual_w, actual_h):
                print(f"⚠️ Resolution mismatch! Expected {self.vtk_resolution}, got ({actual_w}, {actual_h})")
                # 해상도 업데이트
                self.vtk_resolution = (actual_w, actual_h)
        
        img_arr = np.array(image_pil) / 255.0
        h, w = img_arr.shape
        print(f"[DEBUG] Image resolution: {w}x{h}")

        
        # ⭐ Project 3D points to 2D using PyTorch camera
        projection_results = self._project_points_to_2d(self.points_3d)
        
        if not projection_results:
            print("   ⚠️ No points projected to screen!")
            loss_val = 10.0
            loss_tensor = torch.tensor(loss_val, device=self.device)
            return loss_val, loss_tensor
        
        print(f"[DEBUG] Projected {len(projection_results)}/{len(self.points_3d)} points")
        
        # ⭐ Grid Sampling (16개 내외 대표점 추출)
        grid_samples = self.sample_grid_representative_points(
            projection_results, grid_size=4
        )
        
        print(f"[DEBUG] Grid sampled {len(grid_samples)} representative points")
        
        # ⭐ Visibility Check & Classification
        visible_samples = []
        occluded_count = 0
        visibility_results = {}
        
        if self.feature_analyzer:
            # Ray-casting으로 진짜 보이는지 확인
            tf_lut = self._get_current_tf_lut(self.tf.to_nodes())
            camera_pos = self._get_camera_position()
            
            for sample in grid_samples:
                idx = sample['idx']
                point_3d = self.points_3d[idx].cpu().numpy()
                
                is_visible, acc_opacity = self.feature_analyzer.check_point_visibility(
                    point_3d,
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
            # Analyzer 없으면 픽셀 밝기로 판단
            for sample in grid_samples:
                px, py = sample['pt']
                
                # ⭐ Bounds check (VTK 이미지 크기 기준)
                if 0 <= px < w and 0 <= py < h:
                    intensity = img_arr[py, px]
                    
                    if intensity > 0.1:  # Visibility threshold
                        visible_samples.append(sample)
                    else:
                        occluded_count += 1
                else:
                    print(f"⚠️ Point ({px}, {py}) out of bounds ({w}x{h})")
                    occluded_count += 1
        
        total_samples = len(grid_samples)
        vis_ratio = len(visible_samples) / total_samples if total_samples > 0 else 0
        
        # Get current average opacity
        avg_opacity = self.tf.opacity_lut.mean()
        
        # ─────────────────────────────────────────────────────────────
        # [Case A] Mostly Occluded (< 30% visible)
        # ─────────────────────────────────────────────────────────────
        if vis_ratio < 0.3:
            penalty = 5.0 + (1.0 - vis_ratio) * 5.0
            
            # Extra penalty if too transparent
            if avg_opacity < 0.1:
                penalty += (0.1 - avg_opacity.item()) * 10.0
            
            # Differentiable loss: penalize low opacity
            opacity_penalty = (1.0 - avg_opacity) * 5.0
            loss_tensor = opacity_penalty + torch.tensor(penalty - 5.0, device=self.device)
            
            print(f"   👻 Mostly Occluded ({len(visible_samples)}/{total_samples}). Penalty: {penalty:.4f}")
            
            return penalty, loss_tensor
        
        # ─────────────────────────────────────────────────────────────
        # [Case B] Visible (>= 30% visible) - optimize with mask difference
        # ─────────────────────────────────────────────────────────────
        else:
            try:
                # 1) Full Mask (all grid sampled points)
                full_pts_2d = [s['pt'] for s in grid_samples]
                full_input_points = [list(pt) for pt in full_pts_2d]
                full_input_labels = [1] * len(full_input_points)
                full_mask = self.sam_wrapper.predict(image_path, full_input_points, full_input_labels)
                
                # 2) Visible Mask (only visible points)
                visible_pts_2d = [s['pt'] for s in visible_samples]
                visible_input_points = [list(pt) for pt in visible_pts_2d]
                visible_input_labels = [1] * len(visible_input_points)
                visible_mask = self.sam_wrapper.predict(image_path, visible_input_points, visible_input_labels)
                
                if full_mask is None or visible_mask is None:
                    loss_val = 5.0
                    loss_tensor = torch.tensor(loss_val, device=self.device)
                    return loss_val, loss_tensor
                
                # 3) Mask Difference Loss (XOR)
                mask_diff = np.logical_xor(full_mask, visible_mask).astype(float)
                mask_diff_loss = np.mean(mask_diff)
                
                # ⭐ DEBUG: Save masks for inspection
                if self.iteration % 5 == 0:
                    debug_dir = os.path.join(self.temp_dir, "masks")
                    os.makedirs(debug_dir, exist_ok=True)
                    
                    Image.fromarray((full_mask * 255).astype(np.uint8)).save(
                        os.path.join(debug_dir, f"full_mask_{self.iteration}.png")
                    )
                    Image.fromarray((visible_mask * 255).astype(np.uint8)).save(
                        os.path.join(debug_dir, f"visible_mask_{self.iteration}.png")
                    )
                
                # ⭐ Early stopping if converged
                if mask_diff_loss < 0.001:
                    self.converged = True
                    print(f"✅ Converged! MaskDiff={mask_diff_loss:.4f} < 0.001")
                    loss_tensor = torch.tensor(mask_diff_loss * 10.0, device=self.device)
                    return mask_diff_loss * 10.0, loss_tensor
                
                # 4) Calculate opacity penalty for occluded points
                opacity_penalty = 0.0
                
                if self.feature_analyzer and visibility_results:
                    for sample in grid_samples:
                        is_visible, acc_opacity = visibility_results[sample['idx']]
                        if not is_visible:
                            opacity_penalty += acc_opacity * 0.5
                    opacity_penalty /= len(grid_samples)
                else:
                    # Simplified: use average opacity as proxy
                    opacity_penalty = avg_opacity.item() * 0.5 * occluded_count / total_samples
                
                total_loss = mask_diff_loss * 10.0 + opacity_penalty
                
                # Differentiable loss tensor
                # Use image brightness as differentiable proxy
                image_brightness = image_tensor.mean()
                brightness_term = (1.0 - image_brightness) * 0.5
                loss_tensor = brightness_term + torch.tensor(mask_diff_loss * 10.0, device=self.device)
                
                print(f"   📉 Loss: {total_loss:.4f} (MaskDiff={mask_diff_loss:.4f}, OpacityPenalty={opacity_penalty:.4f})")
                
                return total_loss, loss_tensor
                
            except Exception as e:
                print(f"   ❌ SAM error: {e}")
                traceback.print_exc()
                loss_val = 10.0
                loss_tensor = torch.tensor(loss_val, device=self.device)
                return loss_val, loss_tensor
    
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
        return self.tf.to_nodes()
    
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