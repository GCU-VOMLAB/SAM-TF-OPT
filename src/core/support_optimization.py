"""
Optimization Worker for Transfer Function Optimization

백그라운드에서 최적화 루프를 실행하는 워커.
렌더링이 필요할 때만 메인 스레드와 동기화(Sync)합니다.
"""

import os
import numpy as np
import PIL.Image
from PyQt6.QtCore import QObject, pyqtSignal, QMutex, QWaitCondition
from datetime import datetime

# 공통 유틸리티 import
try:
    from utils.common import tf_nodes_to_opacity_lut, sample_grid_representative_points, project_points_to_screen
except ImportError:
    from .utils.common import tf_nodes_to_opacity_lut, sample_grid_representative_points, project_points_to_screen


class OptimizationWorker(QObject):
    """
    백그라운드에서 최적화 루프를 실행하는 워커.
    """
    finished = pyqtSignal()
    result_ready = pyqtSignal(list)
    error_occurred = pyqtSignal(str)
    request_render_sync = pyqtSignal(list)  # arg: new_tf_nodes

    grid_samples_ready = pyqtSignal(list)

    def __init__(self, optimizer, sam_wrapper, gt_mask, gt_text_mask, 
                points_2d, projected_2d_points, initial_3d_points,
                text_points_2d, projected_text_2d_points, clipping_ranges):
        super().__init__()
        self.optimizer = optimizer
        self.sam = sam_wrapper
        self.gt_mask = gt_mask
        self.gt_text_mask = gt_text_mask
        self.points_2d = points_2d
        self.projected_2d_points = projected_2d_points
        self.feature_analyzer = None 
        self.initial_3d_points = initial_3d_points
        self.initial_ray_directions = None
        self.initial_intensities = None
        self.text_points_2d = text_points_2d
        self.projected_text_2d_points = projected_text_2d_points
        self.clipping_ranges = clipping_ranges

        self.save_dir = "./resources/optimization_images/"
        os.makedirs(self.save_dir, exist_ok=True)
        
        # 결과 폴더 변수들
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

        # PyTorch 옵션
        self.use_pytorch = False
        self.pytorch_optimizer = None

    def set_pytorch_optimizer(self, volume_data, spacing, initial_nodes, camera_info, 
                            feature_analyzer=None, use_vtk_rendering=True, 
                            vtk_resolution=None, target_range=None,
                            initial_ray_directions=None):
        """PyTorch Optimizer 설정"""
        from src.core.diff_optimizer import DiffOptimizer
        import torch
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self.pytorch_optimizer = DiffOptimizer(
            volume_data=volume_data,
            spacing=spacing,
            initial_nodes=initial_nodes,
            camera_info=camera_info,
            sam_wrapper=self.sam,
            projection_points_3d=self.initial_3d_points,
            device=device,
            feature_analyzer=feature_analyzer,
            use_vtk_rendering=use_vtk_rendering,
            vtk_resolution=vtk_resolution,
            target_range=target_range,
            initial_ray_directions=initial_ray_directions,
            clipping_ranges=self.clipping_ranges
        )

    def setup_result_folders(self):
        """Optimization 시작 시 결과 저장 폴더 구조 생성"""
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
        """GT Mask를 현재 view에 reprojection하여 저장"""
        if self.result_base_dir is None:
            return
        
        try:
            render_window = renderer.vtk_widget.GetRenderWindow()
            projection_results = project_points_to_screen(
                self.initial_3d_points, renderer.renderer, render_window
            )
            
            if not projection_results:
                print("⚠️ No points to reproject for GT mask")
                return
            
            pts_2d = [p[1] for p in projection_results]
            width, height = render_window.GetSize()
            
            reprojected_mask = np.zeros((height, width), dtype=np.uint8)
            
            for x, y in pts_2d:
                if 0 <= x < width and 0 <= y < height:
                    for dy in range(-3, 4):
                        for dx in range(-3, 4):
                            if dx * dx + dy * dy <= 9:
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
                                new_nodes, visible_samples, all_samples,
                                visibility_results=None):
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
            self._save_points_overlay(image_path, visible_samples, all_samples, iter_num, visibility_results)
            
        except Exception as e:
            print(f"⚠️ Failed to save iteration {iter_num} results: {e}")

    def _save_tf_graph(self, nodes, iter_num):
        """TF Graph 시각화 저장"""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        try:
            opacity_lut = tf_nodes_to_opacity_lut(nodes, lut_size=256)
            
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.bar(range(256), opacity_lut, width=1, color='gray', alpha=0.8)
            
            sorted_nodes = sorted(nodes, key=lambda x: x[0])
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

    def _save_points_overlay(self, image_path, visible_samples, all_samples, iter_num, visibility_results=None):
        """렌더링 이미지 위에 visible(초록)/invisible(빨강) 포인트 + 누적 opacity 표시"""
        from PIL import ImageDraw, ImageFont
        
        try:
            if not image_path or not os.path.exists(image_path):
                return
            
            img = PIL.Image.open(image_path).convert('RGB')
            draw = ImageDraw.Draw(img)
            
            try:
                font = ImageFont.truetype("arial.ttf", 12)
            except:
                font = ImageFont.load_default()
            
            visible_indices = set([s['idx'] for s in visible_samples]) if visible_samples else set()
            
            for sample in all_samples:
                pt = sample['pt']
                idx = sample['idx']
                x, y = int(pt[0]), int(pt[1])
                
                is_visible = idx in visible_indices
                color = (0, 255, 0) if is_visible else (255, 0, 0)
                radius = 5
                
                draw.ellipse([x - radius, y - radius, x + radius, y + radius], 
                            fill=color, outline=(255, 255, 255), width=2)
                
                if visibility_results and idx in visibility_results:
                    _, acc_opacity = visibility_results[idx]
                    opacity_text = f"{acc_opacity:.2f}"
                    text_x = x + radius + 3
                    text_y = y - radius - 5
                    draw.rectangle([text_x - 1, text_y - 1, text_x + 30, text_y + 12], fill=(0, 0, 0, 180))
                    draw.text((text_x, text_y), opacity_text, fill=(255, 255, 255), font=font)
            
            save_path = os.path.join(self.points_overlay_dir, f"iter_{iter_num:03d}.png")
            img.save(save_path)
            
        except Exception as e:
            print(f"⚠️ Points overlay save failed: {e}")

    def run(self):
        try:
            self.setup_result_folders()
            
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
        """기존 Nelder-Mead 최적화"""
        return self.optimizer.optimize(loss_callback=self.calculate_step_loss)

    def _run_pytorch_optimization(self):
        """PyTorch 최적화 실행 (VTK 렌더링 동기화 지원)"""
        num_iterations = 100
        
        for i in range(num_iterations):
            # VTK 렌더링 사용 시 이미지 먼저 요청
            if self.pytorch_optimizer.use_vtk_rendering:
                current_nodes = self.pytorch_optimizer.get_current_nodes()
                
                self.sync_mutex.lock()
                self.latest_image_path = None
                self.request_render_sync.emit(current_nodes)
                is_signaled = self.sync_condition.wait(self.sync_mutex, 5000)
                image_path = self.latest_image_path
                self.sync_mutex.unlock()
                
                if not is_signaled or not image_path:
                    print(f"⚠️ VTK rendering timeout at iteration {i + 1}")
                    continue
                
                self.pytorch_optimizer.set_external_image(image_path)
            
            result = self.pytorch_optimizer.optimize_step()
            
            if result.get('waiting_for_render', False):
                print(f"⏳ Waiting for VTK rendering at iteration {i + 1}...")
                continue
            
            print(f"[PyTorch] Iteration {i + 1}/{num_iterations}: Loss={result['loss']:.4f}")
                
            # 시각화 실험
            # # [NEW] 첫 iteration에서 grid samples 3D 시각화 후 중단
            # if i == 0:
            #     if hasattr(self.pytorch_optimizer, 'last_grid_samples') and self.pytorch_optimizer.last_grid_samples:
            #         grid_3d_points = []
            #         for sample in self.pytorch_optimizer.last_grid_samples:
            #             idx = sample['idx']
            #             if idx < len(self.initial_3d_points):
            #                 grid_3d_points.append(self.initial_3d_points[idx])
                    
            #         print(f"🔵 Emitting {len(grid_3d_points)} grid sample 3D points")
            #         self.grid_samples_ready.emit(grid_3d_points)
                
            #     print("⏹️ Stopping after first iteration for visualization")
            #     break


            # iteration 결과 저장
            if hasattr(self.pytorch_optimizer, 'last_full_mask'):
                self.save_iteration_results(
                    image_path=self.latest_image_path if self.pytorch_optimizer.use_vtk_rendering else result.get('image_path'),
                    full_mask=self.pytorch_optimizer.last_full_mask,
                    visible_mask=self.pytorch_optimizer.last_visible_mask,
                    new_nodes=result['nodes'],
                    visible_samples=self.pytorch_optimizer.last_visible_samples,
                    all_samples=self.pytorch_optimizer.last_grid_samples,
                    visibility_results=getattr(self.pytorch_optimizer, 'last_visibility_results', None)
                )

            if result.get('converged', False):
                print(f"✅ Early stopping at iteration {i + 1}")
                break
            
            if (i + 1) % 10 == 0 and not self.pytorch_optimizer.use_vtk_rendering:
                self.request_render_sync.emit(result['nodes'])
        
        return self.pytorch_optimizer.get_best_nodes()

    def calculate_step_loss(self, params):
        """Nelder-Mead용 Loss 계산 (PyTorch TF 사용하도록 향후 수정 가능)"""
        if self.converged:
            return 0.0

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
            pil_image = PIL.Image.open(image_path).convert('L')
            img_arr = np.array(pil_image) / 255.0
            h, w = img_arr.shape

            render_window = renderer.vtk_widget.GetRenderWindow()
            projection_results = project_points_to_screen(
                self.initial_3d_points, renderer.renderer, render_window
            )
            
            if not projection_results:
                return 10.0

            grid_samples = sample_grid_representative_points(projection_results, grid_size=4)
            
            # Visibility Check & 분류
            visible_samples = []
            occluded_count = 0
            visibility_results = {}
            
            if self.feature_analyzer:
                tf_lut = tf_nodes_to_opacity_lut(new_nodes)
                camera_pos = renderer.renderer.GetActiveCamera().GetPosition()
                
                for sample in grid_samples:
                    idx = sample['idx']
                    initial_ray_dir = None
                    point_intensity = None

                    if hasattr(self, 'initial_ray_directions') and self.initial_ray_directions is not None:
                        if idx < len(self.initial_ray_directions):
                            initial_ray_dir = self.initial_ray_directions[idx]

                    if hasattr(self, 'initial_intensities') and self.initial_intensities is not None:
                        if idx < len(self.initial_intensities):
                            point_intensity = self.initial_intensities[idx]

                    is_visible, acc_opacity = self.feature_analyzer.check_point_visibility(
                        self.initial_3d_points[idx], 
                        camera_pos, 
                        tf_lut,
                        opacity_threshold=0.95,
                        initial_ray_direction=initial_ray_dir,
                        point_intensity=point_intensity
                    )

                    visibility_results[idx] = (is_visible, acc_opacity)
                    if is_visible:
                        visible_samples.append(sample)
                    else:
                        occluded_count += 1
            else:
                visible_samples = grid_samples

            total_samples = len(grid_samples)
            vis_ratio = len(visible_samples) / total_samples if total_samples > 0 else 0

            # 상황별 Loss 계산
            if vis_ratio < 0.3:
                occlusion_penalty = 5.0 + (1.0 - vis_ratio) * 5.0
                if avg_opacity < 0.1: 
                    occlusion_penalty += (0.1 - avg_opacity) * 10.0
                print(f"👻 Mostly Occluded ({len(visible_samples)}/{total_samples}). Penalty: {occlusion_penalty:.4f}")
                return occlusion_penalty

            # SAM Mask 비교
            full_pts_2d = [s['pt'] for s in grid_samples]
            full_input_points = [list(pt) for pt in full_pts_2d]
            full_input_labels = [1] * len(full_input_points)
            full_mask = self.sam.predict(image_path, full_input_points, full_input_labels)
            
            visible_pts_2d = [s['pt'] for s in visible_samples]
            visible_input_points = [list(pt) for pt in visible_pts_2d]
            visible_input_labels = [1] * len(visible_input_points)
            visible_mask = self.sam.predict(image_path, visible_input_points, visible_input_labels)
            
            if full_mask is None or visible_mask is None:
                return 5.0

            self.save_iteration_results(
                image_path=image_path,
                full_mask=full_mask,
                visible_mask=visible_mask,
                new_nodes=new_nodes,
                visible_samples=visible_samples,
                all_samples=grid_samples,
                visibility_results=visibility_results
            )

            # Mask Difference Loss
            mask_diff = np.logical_xor(full_mask, visible_mask).astype(float)
            mask_diff_loss = np.mean(mask_diff)
            
            if mask_diff_loss < 0.001:
                self.converged = True
                print(f"✅ Converged! MaskDiff={mask_diff_loss:.4f} < 0.001")
                return mask_diff_loss * 10.0
            
            # Visibility-weighted Opacity Penalty
            opacity_penalty = 0.0
            for sample in grid_samples:
                is_visible, acc_opacity = visibility_results[sample['idx']]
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
        self.sync_condition.wakeAll()
        self.sync_mutex.unlock()