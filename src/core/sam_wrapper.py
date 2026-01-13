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
        if not self.is_loaded:
            self.load_model()

        best_mask = None
        
        try:
            # [수정] 파일 핸들 안전 처리를 위해 with문 사용
            with Image.open(image_path) as f:
                raw_image = f.convert("RGB")
                width, height = raw_image.size

            input_points = [[points]]  
            input_labels = [[labels]]  

            inputs = self.processor(
                images=raw_image, 
                input_points=input_points, 
                input_labels=input_labels, 
                return_tensors="pt"
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)

            masks = self.processor.post_process_masks(
                outputs.pred_masks.cpu(), 
                inputs["original_sizes"].cpu()
            )
            
            if len(masks) > 0:
                best_mask = masks[0][0, 0, :, :].numpy()
                
        except Exception as e:
            print(f"Prediction Error: {e}")
            raise e
        
        finally:
            # [수정] 메모리 정리 (GUI 앱에서 중요)
            # 변수 참조 제거
            inputs = None
            outputs = None
            
            # CUDA 캐시 비우기 (Segfault 방지 핵심)
            if self.device == "cuda":
                torch.cuda.empty_cache()
            
            # Python GC 강제 수행 (선택사항이나 추천)
            gc.collect()

        return best_mask