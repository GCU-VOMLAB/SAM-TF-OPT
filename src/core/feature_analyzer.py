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

    def analyze_roi_profile(self, screen_coords, tf_lut, peeling_depth=1, sample_mode='surface'):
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
        """
        # 결과 저장용 리스트
        raw_profiles = []           # 전체 프로파일 (Optimization용)
        target_indices_list = []    # 프로파일 내 타겟 인덱스 (Optimization용)
        
        picked_intensities = []     # 선택된 지점 밝기 (Visualization용)
        picked_depths = []          # 선택된 지점 깊이
        picked_world_points = []    # 선택된 지점 좌표 (Visualization용)
        
        for dx, dy in screen_coords:
            # 1. World Ray 생성 -> Model Space로 역변환
            origin, direction = self._get_model_ray(dx, dy)
            if origin is None: continue

            # 2. Ray-Box Intersection
            bounds_max = self.dims * self.spacing 
            t_min, t_max = self._intersect_box(origin, direction, [0,0,0], bounds_max)
            if t_min is None: continue

            # 3. Sampling (전체 구간)
            step_size = min(self.spacing) * 0.5
            steps = np.arange(t_min, t_max, step_size)
            if len(steps) < 2: continue

            pts = origin + direction * steps[:, np.newaxis]
            
            # (X, Y, Z) 데이터 보간 -> 전체 프로파일 획득
            intensities = self._interpolate_xyz(pts)
            
            # 4. Target Depth(t) 계산 (Mode 적용)
            target_t, target_idx = self._find_target_depth_and_index(
                steps, intensities, tf_lut, peeling_depth, sample_mode
            )
            
            if target_t is not None:
                # [Optimization Data] 전체 프로파일 저장
                raw_profiles.append(intensities)
                target_indices_list.append(target_idx)
                
                # [Visualization Data] 단일 지점 정보 저장
                val = intensities[target_idx]
                picked_intensities.append(val)
                picked_depths.append(target_t)
                
                # World 좌표 변환
                model_pt = origin + direction * target_t
                world_pt = self._to_world(model_pt)
                picked_world_points.append(world_pt)

        # 데이터가 없으면 빈 딕셔너리 반환
        if not raw_profiles:
            return {}

        # -----------------------------------------------------------
        # [데이터 후처리] Padding & Formatting
        # -----------------------------------------------------------
        
        # 1. Padding: 가변 길이 배열들을 0으로 채워 직사각형 2D 배열로 변환 (AxisError 해결)
        max_len = max(len(p) for p in raw_profiles)
        num_rays = len(raw_profiles)
        padded_profiles = np.zeros((num_rays, max_len), dtype=np.float32)
        
        for i, p in enumerate(raw_profiles):
            length = len(p)
            padded_profiles[i, :length] = p

        # 2. 타겟 통계 (Range)
        collected_targets = np.array(picked_intensities)
        t_min = np.percentile(collected_targets, 10)
        t_max = np.percentile(collected_targets, 90)

        # 3. 통합 결과 반환
        return {
            # For Optimizer (Cost Function)
            'profiles': padded_profiles,          # 2D Array
            'target_indices': np.array(target_indices_list),
            'target_range': (t_min, t_max),
            
            # For Visualization / Main Window
            'picked_intensities': np.array(picked_intensities),
            'picked_depths': np.array(picked_depths),
            'picked_points': np.array(picked_world_points)
        }

    def _find_target_depth_and_index(self, steps, intensities, tf_lut, peeling_depth, mode):
        """
        Visibility Profile을 분석하여 타겟의 깊이(t)와 배열 인덱스를 반환
        mode='surface' -> 피크 지점
        mode='interval' -> 피크와 피크 사이의 중점 (내부 공간)
        """
        # 1. Opacity Contribution 계산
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
            if acc_alpha > 0.99: break
        
        # 2. Peak Detection
        peaks, _ = find_peaks(np.array(contributions), height=0.01, distance=5)
        
        if len(peaks) <= peeling_depth:
            # 피크가 부족할 경우 마지막 피크라도 반환 (Fallback)
            if len(peaks) > 0:
                idx = peaks[-1]
                return steps[idx], idx
            return None, None

        current_peak_idx = peaks[peeling_depth]

        # Mode 1: Surface (표면)
        if mode == 'surface':
            return steps[current_peak_idx], current_peak_idx

        # Mode 2: Interval (내부 공간)
        elif mode == 'interval':
            if len(peaks) > peeling_depth + 1:
                next_peak_idx = peaks[peeling_depth + 1]
                # 물리적 거리(t) 기준 중점
                t_mid = (steps[current_peak_idx] + steps[next_peak_idx]) / 2.0
                # 인덱스도 중점으로 근사
                idx_mid = (current_peak_idx + next_peak_idx) // 2
                return t_mid, idx_mid
            else:
                # 다음 피크가 없으면 현재 피크 사용
                return steps[current_peak_idx], current_peak_idx
        
        return None, None

    # --- 기존 좌표 변환 헬퍼들 (변경 없음) ---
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
        if not self.actor: return near, wdir
        mat = vtk.vtkMatrix4x4()
        vtk.vtkMatrix4x4.Invert(self.actor.GetMatrix(), mat)
        p4 = mat.MultiplyPoint([near[0], near[1], near[2], 1.0])
        v4 = mat.MultiplyPoint([wdir[0], wdir[1], wdir[2], 0.0])
        return np.array(p4[:3])/p4[3], np.array(v4[:3])

    def _to_world(self, p):
        if not self.actor: return p
        p4 = self.actor.GetMatrix().MultiplyPoint([p[0], p[1], p[2], 1.0])
        return np.array(p4[:3])/p4[3]

    def _intersect_box(self, o, d, bmin, bmax):
        inv_d = 1.0 / (d + 1e-8)
        t1, t2 = (bmin - o) * inv_d, (bmax - o) * inv_d
        tmin, tmax = np.max(np.minimum(t1, t2)), np.min(np.maximum(t1, t2))
        return (max(0, tmin), tmax) if tmax > tmin and tmax > 0 else (None, None)