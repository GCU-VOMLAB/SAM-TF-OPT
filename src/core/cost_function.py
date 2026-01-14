import numpy as np

class VisibilityCostFunction:
    """
    [Relative Visibility Optimization]
    초기 TF(Base LUT)를 기준으로, 타겟은 증폭(Boost)하고 방해물은 억제(Damp)하는 파라미터를 찾습니다.
    """
    def __init__(self, data_packet, base_lut):
        """
        Args:
            data_packet: FeatureAnalyzer 결과
            base_lut: (256,) 초기 TF의 불투명도 배열 (0.0 ~ 1.0)
        """
        self.profiles = data_packet['profiles']
        self.target_indices = data_packet['target_indices']
        self.target_range = data_packet['target_range']
        
        # [NEW] 초기 TF 상태 저장
        self.base_lut = base_lut
        
        # 가중치
        self.weights = {
            'roi_vis': 2.0,   # 타겟 가시성 (중요)
            'occ_pen': 1.5,   # 폐색 억제
            'change_pen': 0.1 # 원본 TF와 너무 달라지면 안됨 (Context 유지)
        }

    def __call__(self, params):
        """
        params: [boost_amp, boost_width, global_damp]
        """
        # 1. 파라미터로 변형된 LUT 생성
        trial_lut = self._modify_lut(params)
        
        # 2. Ray-Casting 시뮬레이션
        score_roi, score_occ = self._simulate_visibility(trial_lut)
        
        # 3. 비용 계산
        loss_roi = (1.0 - score_roi) ** 2
        loss_occ = (score_occ) ** 2
        
        # [NEW] Change Penalty: 원본 TF에서 너무 급격하게 변하는 것을 방지
        # (원래 보던 뷰를 완전히 망가뜨리지 않기 위함)
        diff = np.mean(np.abs(trial_lut - self.base_lut))
        loss_change = diff
        
        return (self.weights['roi_vis'] * loss_roi + 
                self.weights['occ_pen'] * loss_occ + 
                self.weights['change_pen'] * loss_change)

    def _modify_lut(self, params):
        """
        [핵심 로직] Base LUT + Gaussian Boost - Damping
        """
        boost_amp, boost_width, damp_factor = params
        
        # 1. 전체적으로 억제 (배경/방해물 투명화)
        # damp_factor가 1.0이면 유지, 0.0이면 완전 투명
        modified_lut = self.base_lut * damp_factor
        
        # 2. 타겟 영역만 증폭 (Additive Boosting)
        mu = (self.target_range[0] + self.target_range[1]) / 2.0
        x = np.arange(256)
        
        # 타겟 위치에 가우시안 더하기
        gaussian = boost_amp * np.exp(-0.5 * ((x - mu) / (boost_width + 1e-5))**2)
        
        modified_lut += gaussian
        
        return np.clip(modified_lut, 0, 1.0)

    def _simulate_visibility(self, lut):
        # (이전 코드와 동일: Numpy Vectorized Ray-Casting)
        int_profiles = np.clip(self.profiles, 0, 255).astype(int)
        alphas = lut[int_profiles]
        
        one_minus_alpha = 1.0 - alphas
        transmittance = np.cumprod(one_minus_alpha, axis=1)
        transmittance = np.roll(transmittance, 1, axis=1)
        transmittance[:, 0] = 1.0
        
        contributions = alphas * transmittance
        
        num_rays, num_samples = contributions.shape
        idx_matrix = np.tile(np.arange(num_samples), (num_rays, 1))
        target_idx_col = self.target_indices[:, np.newaxis]
        
        roi_mask = (idx_matrix >= target_idx_col - 1) & (idx_matrix <= target_idx_col + 1)
        occ_mask = (idx_matrix < target_idx_col - 1)
        
        avg_roi = np.mean(np.sum(contributions * roi_mask, axis=1))
        avg_occ = np.mean(np.sum(contributions * occ_mask, axis=1))
        
        return avg_roi, avg_occ