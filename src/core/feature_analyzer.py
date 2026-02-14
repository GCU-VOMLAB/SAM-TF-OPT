"""
Feature Analyzer for Volume Rendering Optimization

SAM 마스크 영역에서 3D Feature(Intensity) 및 공간 정보를 추출하는 분석 엔진.
"""

import numpy as np
import vtk
from scipy.ndimage import map_coordinates
from scipy.signal import find_peaks


class FeatureAnalyzer:
    """
    SAM 마스크 영역에서 3D Feature(Intensity) 및 공간 정보를 추출하는 분석 엔진.
    """
    
    def __init__(self, renderer, volume_data, voxel_spacing, volume_actor=None):
        self.renderer = renderer
        self.volume_data = volume_data  # Shape: (X, Y, Z)
        self.spacing = np.array(voxel_spacing)
        self.dims = np.array(volume_data.shape)
        self.actor = volume_actor

    def analyze_roi_profile(self, screen_coords, tf_lut, peeling_depth=1, sample_mode='surface', clipping_ranges=None):
        """
        [최적화 버전] 모든 Ray를 행렬 연산으로 한 번에 처리하여 3D 정보를 추출합니다.
        """
        screen_coords = np.array(screen_coords)
        num_rays = len(screen_coords)
        if num_rays == 0:
            return {}

        # 1. 모든 Ray의 Origin과 Direction을 한 번에 생성
        origins, directions = self._get_model_rays_vectorized(screen_coords)

        # 2. 모든 Ray에 대한 Box Intersection (N, 2)
        t_mins, t_maxs = self._intersect_box_vectorized(origins, directions)
        
        # 교차하지 않는 레이 제외
        valid_ray_mask = t_mins is not None
        if not np.any(valid_ray_mask):
            return {}
        
        # 3. 고정 길이 샘플링 (모든 레이를 동일한 개수로 샘플링하여 행렬화)
        num_samples = 256
        t_steps = np.linspace(t_mins, t_maxs, num_samples, axis=1)
        
        # 모든 샘플의 3D 좌표 계산 (N, M, 3)
        pts = origins[:, np.newaxis, :] + directions[:, np.newaxis, :] * t_steps[:, :, np.newaxis]
        
        # 4. 벌크 보간 (Bulk Interpolation)
        flat_pts = pts.reshape(-1, 3) / self.spacing
        all_intensities = map_coordinates(
            self.volume_data, 
            flat_pts.T, 
            order=1, 
            mode='constant', 
            cval=0
        ).reshape(num_rays, num_samples)

        # 5. Opacity & Peak 분석 (N, M)
        v_min, v_max = self.volume_data.min(), self.volume_data.max()
        norm_v = np.clip(((all_intensities - v_min) / (v_max - v_min + 1e-8) * 255), 0, 255).astype(int)
        alphas = tf_lut[norm_v]

        # Front-to-back 누적 계산
        transmittance = np.cumprod(1.0 - alphas, axis=1)
        prev_transmittance = np.roll(transmittance, 1, axis=1)
        prev_transmittance[:, 0] = 1.0
        contributions = alphas * prev_transmittance

        # 결과 추출용 리스트
        picked_intensities = []
        picked_depths = []
        picked_world_points = []
        target_indices_list = []
        initial_ray_directions = []
        success_indices = []
        
        camera_pos = np.array(self.renderer.GetActiveCamera().GetPosition())

        for i in range(num_rays):
            peaks, props = find_peaks(
                contributions[i], 
                height=0.05,
                distance=3,
                width=True, 
                rel_height=0.5
            )
            
            if len(peaks) == 0:
                continue
            
            peak_contributions = contributions[i][peaks]
            best_peak_idx = np.argmax(peak_contributions)
            
            left_side = props['left_ips'][best_peak_idx]
            right_side = props['right_ips'][best_peak_idx]
            idx = np.random.randint(int(left_side), int(right_side) + 1)
            # idx = int((left_side + right_side) / 2)
                
            target_idx = idx
            target_t = t_steps[i, idx]
            val = all_intensities[i, idx]
            
            model_pt = origins[i] + directions[i] * target_t

            # 클리핑 체크
            if self._is_point_clipped(model_pt, clipping_ranges):
                continue

            target_indices_list.append(target_idx)
            picked_intensities.append(val)
            picked_depths.append(target_t)

            world_pt = self._to_world(model_pt)
            picked_world_points.append(world_pt)

            ray_dir = (world_pt - camera_pos)
            initial_ray_directions.append(ray_dir / (np.linalg.norm(ray_dir) + 1e-8))
            success_indices.append(i)

        if not picked_intensities:
            return {}

        return {
            'profiles': all_intensities[np.array(success_indices)],
            'target_indices': np.array(target_indices_list),
            'target_range': (np.percentile(picked_intensities, 10), np.percentile(picked_intensities, 90)),
            'picked_intensities': np.array(picked_intensities),
            'picked_depths': np.array(picked_depths),
            'picked_points': np.array(picked_world_points),
            'initial_ray_directions': np.array(initial_ray_directions),
            'success_indices': np.array(success_indices)
        }

    def _get_model_rays_vectorized(self, screen_coords):
        """모든 화면 좌표를 한 번에 Model Ray로 변환"""
        num_rays = len(screen_coords)
        origins = np.zeros((num_rays, 3))
        directions = np.zeros((num_rays, 3))
        
        for i, (dx, dy) in enumerate(screen_coords):
            self.renderer.SetDisplayPoint(dx, dy, 0.0)
            self.renderer.DisplayToWorld()
            near = np.array(self.renderer.GetWorldPoint()[:3])
            
            self.renderer.SetDisplayPoint(dx, dy, 1.0)
            self.renderer.DisplayToWorld()
            far = np.array(self.renderer.GetWorldPoint()[:3])
            
            origins[i] = near
            directions[i] = (far - near) / (np.linalg.norm(far - near) + 1e-8)

        # Actor Matrix가 있다면 한 번에 변환
        if self.actor:
            mat = vtk.vtkMatrix4x4()
            vtk.vtkMatrix4x4.Invert(self.actor.GetMatrix(), mat)
            
            orig_4d = np.hstack([origins, np.ones((num_rays, 1))])
            dir_4d = np.hstack([directions, np.zeros((num_rays, 1))])
            
            np_mat = np.array([mat.GetElement(i, j) for i in range(4) for j in range(4)]).reshape(4, 4)
            
            origins = (orig_4d @ np_mat.T)[:, :3]
            directions = (dir_4d @ np_mat.T)[:, :3]
            
        return origins, directions

    def _intersect_box_vectorized(self, o, d, bmin=None, bmax=None):
        """Ray-Box Intersection의 벡터화 버전"""
        if bmin is None:
            bmin = np.array([0, 0, 0])
        if bmax is None:
            bmax = self.dims * self.spacing
        
        inv_d = 1.0 / (d + 1e-8)
        t1 = (bmin - o) * inv_d
        t2 = (bmax - o) * inv_d
        
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        
        valid = (tmax > tmin) & (tmax > 0)
        tmin_final = np.where(valid, np.maximum(0, tmin), 0)
        tmax_final = np.where(valid, tmax, 0)
        
        return tmin_final, tmax_final

    def _is_point_clipped(self, point_model_space, clipping_ranges):
        """
        포인트가 클리핑 범위 밖인지 체크
        """
        if clipping_ranges is None:
            return False
        
        bounds_max = self.dims * self.spacing
        normalized = point_model_space / bounds_max
        
        axes = ['x', 'y', 'z']
        for i, axis in enumerate(axes):
            if axis in clipping_ranges:
                min_val, max_val = clipping_ranges[axis]
                if normalized[i] < min_val or normalized[i] > max_val:
                    return True
        
        return False

    def _to_world(self, p):
        """Model space → World space 변환"""
        if not self.actor:
            return p
        p4 = self.actor.GetMatrix().MultiplyPoint([p[0], p[1], p[2], 1.0])
        return np.array(p4[:3]) / p4[3]