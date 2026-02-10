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
    Visualization을 위한 'Single Point' 추출과 Optimization을 위한 'Full Profile' 수집을 동시에 수행합니다.
    """
    
    def __init__(self, renderer, volume_data, voxel_spacing, volume_actor=None):
        self.renderer = renderer
        self.volume_data = volume_data  # Shape: (X, Y, Z)
        self.spacing = np.array(voxel_spacing)
        self.dims = np.array(volume_data.shape)
        self.actor = volume_actor

    def analyze_roi_profil_old(self, screen_coords, tf_lut, peeling_depth=1, sample_mode='surface'):
        """
        마스크 내 Ray들을 추적하여 3D 정보를 추출합니다.
        
        Args:
            screen_coords: ROI 내 화면 좌표 리스트
            tf_lut: Transfer Function Lookup Table
            peeling_depth: 깊이 벗겨낼 횟수 (0-based index)
            sample_mode: 'surface' (표면 값) 또는 'interval' (표면과 다음 표면 사이의 값)
            
        Returns:
            Dictionary containing:
            - 'profiles': (N, M) 2D Array of intensity profiles (Zero-padded)
            - 'target_indices': (N,) Indices of the target point in each profile
            - 'picked_points': List of (x, y, z) world coordinates
            - 'picked_intensities': List of intensity values at picked points
            - 'target_range': (min, max) intensity range of targets
            - 'initial_ray_directions': List of normalized ray directions (camera → point)
        """
        # 결과 저장용 리스트
        raw_profiles = []
        target_indices_list = []
        picked_intensities = []
        picked_depths = []
        picked_world_points = []
        initial_ray_directions = []
        
        # 카메라 위치 가져오기
        camera = self.renderer.GetActiveCamera()
        camera_position = np.array(camera.GetPosition())
        
        for dx, dy in screen_coords:
            # 1. World Ray 생성 -> Model Space로 역변환
            origin, direction = self._get_model_ray(dx, dy)
            if origin is None:
                continue

            # 2. Ray-Box Intersection
            bounds_max = self.dims * self.spacing 
            t_min, t_max = self._intersect_box(origin, direction, [0, 0, 0], bounds_max)
            if t_min is None:
                continue

            # 3. Sampling (전체 구간)
            step_size = min(self.spacing) * 0.5
            steps = np.arange(t_min, t_max, step_size)
            if len(steps) < 2:
                continue

            pts = origin + direction * steps[:, np.newaxis]
            
            # (X, Y, Z) 데이터 보간 -> 전체 프로파일 획득
            intensities = self._interpolate_xyz(pts)
            
            # 4. Target Depth(t) 계산 (Mode 적용)
            target_t, target_idx = self._find_target_depth_and_index(
                steps, intensities, tf_lut, peeling_depth, sample_mode
            )
            
            if target_t is not None:
                # 전체 프로파일 저장
                raw_profiles.append(intensities)
                target_indices_list.append(target_idx)
                
                # 단일 지점 정보 저장
                val = intensities[target_idx]
                picked_intensities.append(val)
                picked_depths.append(target_t)
                
                # World 좌표 변환
                model_pt = origin + direction * target_t
                world_pt = self._to_world(model_pt)
                picked_world_points.append(world_pt)
                
                # Initial ray direction 계산 및 저장 (Camera → Point)
                ray_direction_world = world_pt - camera_position
                ray_direction_normalized = ray_direction_world / (np.linalg.norm(ray_direction_world) + 1e-8)
                initial_ray_directions.append(ray_direction_normalized)

        # 데이터가 없으면 빈 딕셔너리 반환
        if not raw_profiles:
            return {}

        # 데이터 후처리: Padding & Formatting
        max_len = max(len(p) for p in raw_profiles)
        num_rays = len(raw_profiles)
        padded_profiles = np.zeros((num_rays, max_len), dtype=np.float32)
        
        for i, p in enumerate(raw_profiles):
            length = len(p)
            padded_profiles[i, :length] = p

        # 타겟 통계 (Range)
        collected_targets = np.array(picked_intensities)
        t_min = np.percentile(collected_targets, 10)
        t_max = np.percentile(collected_targets, 90)

        return {
            'profiles': padded_profiles,
            'target_indices': np.array(target_indices_list),
            'target_range': (t_min, t_max),
            'picked_intensities': np.array(picked_intensities),
            'picked_depths': np.array(picked_depths),
            'picked_points': np.array(picked_world_points),
            'initial_ray_directions': np.array(initial_ray_directions)
        }


    def analyze_roi_profile(self, screen_coords, tf_lut, peeling_depth=1, sample_mode='surface', clipping_ranges=None):
        """
        [최적화 버전] 모든 Ray를 행렬 연산으로 한 번에 처리하여 3D 정보를 추출합니다.
        """
        screen_coords = np.array(screen_coords)
        num_rays = len(screen_coords)
        if num_rays == 0: return {}

        # 1. 모든 Ray의 Origin과 Direction을 한 번에 생성
        origins, directions = self._get_model_rays_vectorized(screen_coords)

        # 2. 모든 Ray에 대한 Box Intersection (N, 2)
        t_mins, t_maxs = self._intersect_box_vectorized(origins, directions)
        
        # 교차하지 않는 레이 제외
        valid_ray_mask = t_mins is not None
        if not np.any(valid_ray_mask): return {}
        
        # 3. 고정 길이 샘플링 (모든 레이를 동일한 개수로 샘플링하여 행렬화)
        num_samples = 256  # 샘플 개수 (성능/정밀도 조절 가능)
        t_steps = np.linspace(t_mins, t_maxs, num_samples, axis=1) # (N, M)
        
        # 모든 샘플의 3D 좌표 계산 (N, M, 3)
        pts = origins[:, np.newaxis, :] + directions[:, np.newaxis, :] * t_steps[:, :, np.newaxis]
        
        # 4. 벌크 보간 (Bulk Interpolation) - 딱 한 번 호출
        flat_pts = pts.reshape(-1, 3) / self.spacing
        all_intensities = map_coordinates(
            self.volume_data, 
            flat_pts.T, 
            order=1, 
            mode='constant', 
            cval=0
        ).reshape(num_rays, num_samples)

        # 5. Opacity & Peak 분석 (N, M)
        # 루프를 최소화하기 위해 vectorized 연산 사용
        v_min, v_max = self.volume_data.min(), self.volume_data.max()
        norm_v = np.clip(((all_intensities - v_min) / (v_max - v_min + 1e-8) * 255), 0, 255).astype(int)
        alphas = tf_lut[norm_v] # (N, M)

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

        # Peak 분석은 레이별로 특성이 다르므로 루프를 돌리되, 
        # 내부 무거운 연산이 이미 끝났으므로 매우 빠릅니다.
        for i in range(num_rays):
            peaks, props = find_peaks(contributions[i], 
                                        height=0.05,
                                        distance=3,
                                        width=True, 
                                        rel_height=0.5)
            
            if i < 10:
                print(f"   Ray {i}: peaks found = {len(peaks)}")
            
            if len(peaks) == 0:
                continue
            
            peak_contributions = contributions[i][peaks]
            best_peak_idx = np.argmax(peak_contributions)
            
            left_side = props['left_ips'][best_peak_idx]
            right_side = props['right_ips'][best_peak_idx]
            idx = int((left_side + right_side) / 2)
                
            target_idx = idx
            target_t = t_steps[i, idx]
            val = all_intensities[i, idx]
            
            model_pt = origins[i] + directions[i] * target_t

            # ⭐ 클리핑 체크를 먼저!
            if self._is_point_clipped(model_pt, clipping_ranges):
                continue  # 클리핑된 포인트는 스킵

            # 클리핑 안 된 경우에만 저장 (한 번만!)
            target_indices_list.append(target_idx)
            picked_intensities.append(val)
            picked_depths.append(target_t)

            world_pt = self._to_world(model_pt)
            picked_world_points.append(world_pt)

            ray_dir = (world_pt - camera_pos)
            initial_ray_directions.append(ray_dir / (np.linalg.norm(ray_dir) + 1e-8))
            success_indices.append(i)

        if not picked_intensities: return {}

        return {
            'profiles': all_intensities[np.array(success_indices)],
            'target_indices': np.array(target_indices_list),
            'target_range': (np.percentile(picked_intensities, 10), np.percentile(picked_intensities, 90)),
            'picked_intensities': np.array(picked_intensities),
            'picked_depths': np.array(picked_depths),
            'picked_points': np.array(picked_world_points),
            'initial_ray_directions': np.array(initial_ray_directions)
        }

    def _get_model_rays_vectorized(self, screen_coords):
        """모든 화면 좌표를 한 번에 Model Ray로 변환"""
        num_rays = len(screen_coords)
        origins = np.zeros((num_rays, 3))
        directions = np.zeros((num_rays, 3))
        
        # VTK 렌더러 호출은 어쩔 수 없이 루프를 돌리지만, 최소한의 정보만 가져옴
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
            
            # 행렬 연산용 4D 좌표 변환
            orig_4d = np.hstack([origins, np.ones((num_rays, 1))])
            dir_4d = np.hstack([directions, np.zeros((num_rays, 1))])
            
            # NumPy용으로 VTK 행렬 변환
            np_mat = np.array([mat.GetElement(i, j) for i in range(4) for j in range(4)]).reshape(4, 4)
            
            origins = (orig_4d @ np_mat.T)[:, :3]
            directions = (dir_4d @ np_mat.T)[:, :3]
            
        return origins, directions

    def _intersect_box_vectorized(self, o, d, bmin=None, bmax=None):
        """Ray-Box Intersection의 벡터화 버전"""
        if bmin is None: bmin = np.array([0, 0, 0])
        if bmax is None: bmax = self.dims * self.spacing
        
        inv_d = 1.0 / (d + 1e-8)
        t1 = (bmin - o) * inv_d
        t2 = (bmax - o) * inv_d
        
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        
        # 교차하지 않는 경우 처리
        valid = (tmax > tmin) & (tmax > 0)
        tmin_final = np.where(valid, np.maximum(0, tmin), 0)
        tmax_final = np.where(valid, tmax, 0)
        
        return tmin_final, tmax_final

    def _find_target_depth_and_index(self, steps, intensities, tf_lut, peeling_depth, mode):
        """
        Visibility Profile을 분석하여 타겟의 깊이(t)와 배열 인덱스를 반환
        """
        # Opacity Contribution 계산
        v_min, v_max = self.volume_data.min(), self.volume_data.max()
        denom = v_max - v_min if v_max != v_min else 1.0
        norm_v = ((intensities - v_min) / denom * 255).astype(int)
        norm_v = np.clip(norm_v, 0, 255)
        alphas = tf_lut[norm_v]

        acc_alpha = 0.0
        contributions = []
        for a in alphas:
            c = a * (1.0 - acc_alpha)
            contributions.append(c)
            acc_alpha += c
            if acc_alpha > 0.99:
                break
        
        # Peak Detection
        peaks, _ = find_peaks(np.array(contributions), height=0.01, distance=5)
        
        if len(peaks) <= peeling_depth:
            if len(peaks) > 0:
                idx = peaks[-1]
                return steps[idx], idx
            return None, None

        current_peak_idx = peaks[peeling_depth]

        if mode == 'surface':
            return steps[current_peak_idx], current_peak_idx
        elif mode == 'interval':
            if len(peaks) > peeling_depth + 1:
                next_peak_idx = peaks[peeling_depth + 1]
                t_mid = (steps[current_peak_idx] + steps[next_peak_idx]) / 2.0
                idx_mid = (current_peak_idx + next_peak_idx) // 2
                return t_mid, idx_mid
            else:
                return steps[current_peak_idx], current_peak_idx
        
        return None, None

    def _is_point_clipped(self, point_model_space, clipping_ranges):
        """
        포인트가 클리핑 범위 밖인지 체크
        
        Args:
            point_model_space: (x, y, z) 모델 좌표
            clipping_ranges: {'x': [min, max], 'y': [min, max], 'z': [min, max]} (정규화 0~1)
        
        Returns:
            True if clipped (범위 밖), False if visible (범위 안)
        """
        if clipping_ranges is None:
            return False  # 클리핑 비활성화면 항상 visible
        
        # 볼륨 bounds 계산
        bounds_max = self.dims * self.spacing
        
        # 정규화된 좌표로 변환 (0~1)
        normalized = point_model_space / bounds_max
        
        # 각 축별로 클리핑 범위 체크
        axes = ['x', 'y', 'z']
        for i, axis in enumerate(axes):
            if axis in clipping_ranges:
                min_val, max_val = clipping_ranges[axis]
                if normalized[i] < min_val or normalized[i] > max_val:
                    return True  # 범위 밖 = clipped
        
        return False  # 범위 안 = visible

    def check_point_visibility(self, world_point, camera_position, tf_lut, opacity_threshold=0.95, 
                               initial_ray_direction=None, point_intensity=None):
        """
        3D point가 현재 카메라에서 보이는지 ray-casting으로 확인 (벡터화 버전)
        
        Args:
            world_point: (x, y, z) world coordinates
            camera_position: (x, y, z) camera world position
            tf_lut: Opacity lookup table (256,)
            opacity_threshold: 누적 opacity 임계값 (default: 0.95)
            initial_ray_direction: (optional) 초기 샘플링 시 ray 방향 (Camera → Point)
            point_intensity: (optional) Point의 intensity 값 (gradient skip용)
            
        Returns:
            (bool, float): (가시성 여부, 누적 opacity)
        """
        # Ray 방향 계산
        ray_origin = np.array(camera_position)
        ray_target = np.array(world_point)
        ray_direction = ray_target - ray_origin
        ray_length = np.linalg.norm(ray_direction)
        
        if ray_length < 1e-6:
            return True, 0.0
        
        ray_direction = ray_direction / ray_length
        
        # 각도 체크: 초기 방향과 현재 방향의 각도 차이 확인
        angle_threshold_deg = 90.0
        skip_same_intensity = False
        
        if initial_ray_direction is not None:
            dot_product = np.dot(ray_direction, initial_ray_direction)
            dot_product = np.clip(dot_product, -1.0, 1.0)
            angle_rad = np.arccos(dot_product)
            angle_deg = np.degrees(angle_rad)
            
            if angle_deg >= angle_threshold_deg:
                skip_same_intensity = True
        
        # 벡터화: 모든 샘플 포인트를 한 번에 생성
        step_size = min(self.spacing) * 0.5
        num_steps = int(ray_length / step_size)
        
        if num_steps == 0:
            return True, 0.0
            
        t_values = np.arange(num_steps) * step_size
        sample_positions = ray_origin[:, None] + ray_direction[:, None] * t_values  # (3, N)
        
        # Model space 변환 (actor가 있을 경우)
        if self.actor:
            mat = vtk.vtkMatrix4x4()
            vtk.vtkMatrix4x4.Invert(self.actor.GetMatrix(), mat)
            
            transformed = []
            for i in range(num_steps):
                p = sample_positions[:, i]
                p4 = mat.MultiplyPoint([p[0], p[1], p[2], 1.0])
                transformed.append(np.array(p4[:3]) / p4[3])
            sample_positions = np.array(transformed).T
        
        # Voxel 좌표로 변환
        voxel_positions = sample_positions / self.spacing[:, None]
        
        # 범위 체크 마스크
        valid_mask = (
            (voxel_positions[0] >= 0) & (voxel_positions[0] < self.dims[0]) &
            (voxel_positions[1] >= 0) & (voxel_positions[1] < self.dims[1]) &
            (voxel_positions[2] >= 0) & (voxel_positions[2] < self.dims[2])
        )
        
        if not valid_mask.any():
            return True, 0.0
        
        # 한 번에 모든 intensity 샘플링
        intensities = map_coordinates(
            self.volume_data,
            voxel_positions,
            order=1,
            mode='constant',
            cval=0
        )
        
        # Gradient 기반 Skip 로직
        start_index = 0
        if skip_same_intensity and point_intensity is not None:
            valid_intensities = intensities[valid_mask]
            
            if len(valid_intensities) > 2:
                intensity_gradient = np.abs(np.diff(valid_intensities))
                median_grad = np.median(intensity_gradient)
                
                if median_grad > 1e-6:
                    threshold = median_grad * 3.0
                    significant_changes = np.where(intensity_gradient > threshold)[0]
                    
                    if len(significant_changes) > 0:
                        skip_until = significant_changes[0] + 1
                        valid_indices = np.where(valid_mask)[0]
                        if skip_until < len(valid_indices):
                            start_index = valid_indices[skip_until]
        
        # Opacity 계산 (벡터화)
        v_min, v_max = self.volume_data.min(), self.volume_data.max()
        norm_intensities = (intensities - v_min) / (v_max - v_min + 1e-8)
        lut_indices = np.clip((norm_intensities * 255).astype(int), 0, 255)
        alphas = tf_lut[lut_indices]
        
        # Front-to-back compositing
        valid_alphas = alphas[valid_mask]
        
        if start_index > 0:
            valid_alphas = valid_alphas[start_index:]

        accumulated_opacity = 0.0
        for alpha in valid_alphas:
            accumulated_opacity += alpha * (1.0 - accumulated_opacity)
            if accumulated_opacity > opacity_threshold:
                return False, accumulated_opacity
        
        return True, accumulated_opacity

    # --- 좌표 변환 헬퍼들 ---
    def _interpolate_xyz(self, pts):
        idx_pts = pts / self.spacing
        return map_coordinates(self.volume_data, idx_pts.T, order=1, mode='constant', cval=0)

    def _get_model_ray(self, dx, dy):
        self.renderer.SetDisplayPoint(dx, dy, 0.0)
        self.renderer.DisplayToWorld()
        near = np.array(self.renderer.GetWorldPoint()[:3])
        self.renderer.SetDisplayPoint(dx, dy, 1.0)
        self.renderer.DisplayToWorld()
        far = np.array(self.renderer.GetWorldPoint()[:3])
        wdir = (far - near) / (np.linalg.norm(far - near) + 1e-8)
        
        if not self.actor:
            return near, wdir
            
        mat = vtk.vtkMatrix4x4()
        vtk.vtkMatrix4x4.Invert(self.actor.GetMatrix(), mat)
        p4 = mat.MultiplyPoint([near[0], near[1], near[2], 1.0])
        v4 = mat.MultiplyPoint([wdir[0], wdir[1], wdir[2], 0.0])
        return np.array(p4[:3]) / p4[3], np.array(v4[:3])

    def _to_world(self, p):
        if not self.actor:
            return p
        p4 = self.actor.GetMatrix().MultiplyPoint([p[0], p[1], p[2], 1.0])
        return np.array(p4[:3]) / p4[3]

    def _intersect_box(self, o, d, bmin, bmax):
        inv_d = 1.0 / (d + 1e-8)
        t1, t2 = (bmin - o) * inv_d, (bmax - o) * inv_d
        tmin, tmax = np.max(np.minimum(t1, t2)), np.min(np.maximum(t1, t2))
        return (max(0, tmin), tmax) if tmax > tmin and tmax > 0 else (None, None)