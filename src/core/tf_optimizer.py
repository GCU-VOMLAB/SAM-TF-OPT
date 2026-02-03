import numpy as np
from scipy.optimize import minimize
import cma

class TFOptimizer:
    def __init__(self, analyzer_data, current_tf_nodes):
        """
        Args:
            analyzer_data: FeatureAnalyzer 결과
            current_tf_nodes: 현재 적용 중인 TF 노드 리스트 (초기 상태)
        """
        self.data = analyzer_data
        self.initial_nodes = current_tf_nodes
        self.tents_base_info = self._extract_all_tents(self.initial_nodes)

        self.x0 = []
        for tent in self.tents_base_info:
            self.x0.append(float(tent['peak']))
        self.external_loss_callback = None # [NEW] 콜백 저장용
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

    def optimize(self, ftol=1e-3, maxiter=50, loss_callback=None):
        """
        loss_callback: 함수(현재_파라미터) -> float
        이것이 제공되면 내부 loss_function 대신 외부 로직(렌더링+SAM)을 수행함
        """
        self.external_loss_callback = loss_callback
        
        res = minimize(
            self.loss_wrapper, # 래퍼 함수 사용
            self.x0,
            method='Nelder-Mead',
            options={'xatol': ftol, 'maxiter': maxiter}
        )
        return self._apply_all_tents_to_nodes(res.x)

    def loss_wrapper(self, params):
        """Minimizer가 호출하는 함수"""
        if self.external_loss_callback:
            # 외부(Service)에서 정의한 복잡한 로직(렌더링->SAM->IoU) 실행
            return self.external_loss_callback(params)
        else:
            # 기본 로직 (테스트용)
            return np.random.random()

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