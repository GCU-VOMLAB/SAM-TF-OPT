# src/core/sam_wrapper.py
import numpy as np
from PIL import Image
import torch
import gc # 가비지 컬렉터 추가

class SAMWrapper:
    def __init__(self):
        self.model = None
        self.processor = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.is_loaded = False

    def load_model(self):
        if self.is_loaded:
            return

        print(f"Loading SAM3 Model (device: {self.device})...", flush=True)

        try:
            from huggingface_hub import login
            login(token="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")
            from transformers import Sam3TrackerProcessor, Sam3TrackerModel
            
            self.model = Sam3TrackerModel.from_pretrained("facebook/sam3").to(self.device)
            self.processor = Sam3TrackerProcessor.from_pretrained("facebook/sam3")
            self.is_loaded = True
            print("SAM3 Model Loaded Successfully.", flush=True)
            
        except Exception as e:
            print(f"Failed to load SAM3 model: {e}")
            raise e

    def predict(self, image_path, points, labels):
        """
        Args:
            image_path (str): 이미지 경로
            points (list): [(x, y), ...] 형태의 2D 좌표 리스트
            labels (list): [1, 0, ...] 형태의 라벨 리스트
        """
        if not self.is_loaded:
            self.load_model()

        best_mask = None
        inputs = None
        outputs = None
        
        try:
            with Image.open(image_path) as f:
                raw_image = f.convert("RGB")
                # 이미지 사이즈 확인 (필요 시 디버깅용)
                # width, height = raw_image.size

            # [핵심 수정] 
            # SAM3 Processor는 엄격한 4레벨 중첩 리스트를 요구합니다: 
            # [Batch, Frame(Object), Point, Coordinate]
            # 입력받은 points가 튜플이나 numpy 배열일 수 있으므로 순수 list로 변환합니다.
            if not isinstance(points, list):
                #points -> tuple이면 list로 변환
                points = [list(points)]
                
            # 1. Coordinate Level 변환 (tuple -> list) & Point Level 구성
            clean_points = [ [float(p[0]), float(p[1])] for p in points ]
            clean_labels = [ int(l) for l in labels ]

            # 2. Frame & Batch Level 추가
            # 구조: [ [ points_list ] ] -> Batch 1, Frame 1
            input_points = [[clean_points]]  
            input_labels = [[clean_labels]]  

            # Processor 호출 시 images도 리스트로 감싸서 배치 차원을 맞춰줍니다.
            inputs = self.processor(
                images=[raw_image],         # [Batch]
                input_points=input_points,  # [Batch, Frame, Point, Coord]
                input_labels=input_labels,  # [Batch, Frame, Point]
                return_tensors="pt"
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)

            # 후처리
            masks = self.processor.post_process_masks(
                outputs.pred_masks.cpu(), 
                inputs["original_sizes"].cpu()
            )
            
            # 결과 추출 (Batch 0, Frame 0, Object 0)
            if len(masks) > 0:
                # masks shape structure might vary, taking the first valid mask
                best_mask = masks[0][0, 0, :, :].numpy()
                
        except Exception as e:
            print(f"Prediction Error: {e}")
            import traceback
            traceback.print_exc()
            raise e
        
        finally:
            # 메모리 정리
            inputs = None
            outputs = None
            
            if self.device == "cuda":
                torch.cuda.empty_cache()
            
            gc.collect()

        return best_mask