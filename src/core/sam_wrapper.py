import numpy as np
from PIL import Image
import torch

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
            # Hugging Face Transformers 라이브러리 사용 (스크린샷 기반)
            from transformers import Sam3TrackerProcessor, Sam3TrackerModel
            
            # 모델과 프로세서 로드
            self.model = Sam3TrackerModel.from_pretrained("facebook/sam3").to(self.device)
            self.processor = Sam3TrackerProcessor.from_pretrained("facebook/sam3")
            self.is_loaded = True
            print("SAM3 Model Loaded Successfully.", flush=True)
            
        except Exception as e:
            print(f"Failed to load SAM3 model: {e}")
            raise e

    def predict(self, image_path, points, labels):
        """
        points: [[x, y], [x, y], ...]
        labels: [1, 0, ...] (1: positive, 0: negative)
        """
        if not self.is_loaded:
            self.load_model()

        # 1. 이미지 로드
        raw_image = Image.open(image_path).convert("RGB")
        width, height = raw_image.size

        # 2. 입력 데이터 전처리
        # Transformers SAM3는 비디오 트래킹 기반이라 차원이 복잡할 수 있으나, 
        # 단일 이미지의 경우 아래 형식을 맞춥니다.
        # input_points shape: [batch_size, sequence_length, num_points, 2]
        # 단일 이미지 추론이므로 batch=1, sequence=1로 처리
        
        input_points = [[points]]  # Shape: (1, 1, N, 2)
        input_labels = [[labels]]  # Shape: (1, 1, N)

        # 3. 프로세서 실행
        inputs = self.processor(
            images=raw_image, 
            input_points=input_points, 
            input_labels=input_labels, 
            return_tensors="pt"
        ).to(self.device)

        # 4. 추론 (No Grad)
        with torch.no_grad():
            outputs = self.model(**inputs)

        # 5. 후처리 (Post Process)
        # target_sizes는 원본 이미지 크기
        masks = self.processor.post_process_masks(
            outputs.pred_masks.cpu(), 
            inputs["original_sizes"].cpu(), 
            inputs["reshaped_input_sizes"].cpu()
        )
        
        # masks[0]은 첫번째 배치의 결과. 
        # 보통 shape: (num_frames, num_masks, height, width) -> 여기선 frame=1
        # 가장 높은 점수의 마스크 하나만 반환하거나 전체 반환
        if len(masks) > 0:
            # 첫 번째 프레임의 첫 번째 마스크 (가장 점수가 높은 것)
            # 마스크 텐서: (batch, frame, mask_idx, H, W)
            # 여기서는 numpy array (H, W) 형태로 변환해서 반환
            best_mask = masks[0][0, 0, :, :].numpy() # boolean array
            return best_mask
            
        return None