import numpy as np
from scipy.optimize import minimize
from src.core.cost_function import VisibilityCostFunction

class TFOptimizer:
    def __init__(self, analyzer_data, current_tf_nodes):
        """
        Args:
            analyzer_data: FeatureAnalyzer 결과
            current_tf_nodes: 현재 적용 중인 TF 노드 리스트 (초기 상태)
        """
        self.data = analyzer_data
        self.initial_nodes = current_tf_nodes
        
        # print(type(self.data['projected_2d_points']))
        # print(self.data['projected_2d_points'])

        # 초기 Nodes를 256 LUT 배열로 변환
        # self.base_lut = self._nodes_to_lut(current_tf_nodes)
        self.tents_base_info = self._extract_all_tents(self.initial_nodes)

        # 비용 함수 초기화 (Base LUT 전달)
        # self.cost_function = VisibilityCostFunction(analyzer_data, self.base_lut)
        self.x0 = []
        for tent in self.tents_base_info:
            self.x0.append(float(tent['peak']))

    def _extract_all_tents(self, nodes):
        """
        [Intensity, R, G, B, A] 노드 리스트에서 개별 Tent 구조를 분리 및 추출
        결과: [{'mu': 중심, 'r':.., 'g':.., 'b':.., 'range':.., 'peak':..}, ...]
        """
        tents = []
        n = len(nodes)
        i = 0
        
        while i < n:
            # Opacity가 있는 노드(Peak 후보) 찾기
            if nodes[i][4] > 0:
                # 현재 노드가 Peak라고 가정 (주변 0-opacity 노드 확인)
                peak_node = nodes[i]
                left_node = nodes[i-1] if i > 0 else nodes[i]
                right_node = nodes[i+1] if i < n-1 else nodes[i]
                
                # 파라미터 계산
                mu = peak_node[0]
                
                # ✅ Range: Peak에서 양 끝점까지의 '반지름' (평균 거리)
                left_dist = left_node[0]
                right_dist = right_node[0]
                op_range = (left_dist + right_dist) / 2.0  # 평균 반지름
                
                # ✅ Peak opacity 값
                op_peak = peak_node[4]
                
                tents.append({
                    'mu': mu,
                    'r': peak_node[1], 'g': peak_node[2], 'b': peak_node[3],
                    'left': left_dist,
                    'right' : right_dist,
                    'peak': op_peak
                })
                i += 2 # Peak와 Right Boundary를 건너뜀
            else:
                i += 1
        
        print(f"📊 Detected {len(tents)} Tents from TF nodes.")
        return tents

    def optimize(self, ftol=1e-3, maxiter=50):
        # [조건 6] Nelder-Mead 알고리즘 사용 (다중 파라미터 최적화)
        res = minimize(
            self.loss_function,
            self.x0,
            method='Nelder-Mead',
            options={'xatol': ftol, 'maxiter': maxiter}
        )
        
        # 최적화된 파라미터로 노드 재구성
        return self._apply_all_tents_to_nodes(res.x)

    def loss_function(self, params):
        """
        [조건 5] SAM 결과와 GT Mask의 차이 계산
        params: [range1, peak1, range2, peak2, ...]
        data['2d_point']
        data['GT_3d_mask']

        1. 2d point(1번 - main_window랑 연결) -> sam -> mask vs GT mask -> loss
        2. {intermediate TF -> Rendering} -> 2d point -> sam -> mask vs GT mask -> loss
        3. 수렴할 때까지 반복
        """
        print(params)
        loss = np.random.random()
        return loss

    def _apply_all_tents_to_nodes(self, optimized_params):
        """최적화된 파라미터 리스트를 다시 GUI용 [I, R, G, B, A] 노드 리스트로 변환"""
        new_nodes = []
        
        for i, tent in enumerate(self.tents_base_info):
            # 최적화된 값 추출 (2개씩 한 쌍)
            op_peak = max(0.0, min(1, optimized_params[i]))
            
            lft = tent['left']
            rgt = tent['right']
            mu = tent['mu']
            r, g, b = tent['r'], tent['g'], tent['b']
            
            # Tent 재구성 (Left 0, Peak, Right 0)
            new_nodes.append([lft, 0.0, 0.0, 0.0, 0.0])
            new_nodes.append([mu, r, g, b, op_peak])
            new_nodes.append([rgt, 0.0, 0.0, 0.0, 0.0])
            
        return sorted(new_nodes, key=lambda x: x[0])