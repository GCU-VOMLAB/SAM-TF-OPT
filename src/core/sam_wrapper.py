import numpy as np
from PIL import Image

class SAMWrapper:
    def __init__(self):
        self.model = None
        self.processor = None
        self.is_loaded = False

    def load_model(self):
        if self.is_loaded:
            return

        print("Loading SAM3 Model...", flush=True)

        # ✅ 지연 import: PyQt/VTK/OpenCV 등과의 충돌을 크게 줄임
        import torch  # noqa: F401
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        self.model = build_sam3_image_model()
        self.processor = Sam3Processor(self.model)
        self.is_loaded = True

        print("SAM3 Model Loaded.", flush=True)

    def predict(self, image_path, points, labels):
        if not self.is_loaded:
            self.load_model()

        image = Image.open(image_path).convert("RGB")
        state = self.processor.set_image(image)

        output = self.processor.set_point_prompt(
            state=state,
            points=points,
            labels=labels
        )

        masks = output["masks"]
        scores = output["scores"]
        if len(masks) > 0:
            best_idx = int(np.argmax(scores))
            return masks[best_idx]
        return None
