"""YOLOv4 ile nesne tespiti yapan küçük bir sınıf.

Model OpenCV'nin DNN modülüyle yüklenir; PyTorch veya Darknet kurmaya gerek yoktur.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Detection:
    """Tek bir tespit: sınıf adı, güven skoru ve (x, y, genişlik, yükseklik) kutusu."""

    class_id: int
    label: str
    confidence: float
    box: tuple


class YoloDetector:
    def __init__(self, cfg_path, weights_path, names_path, input_size=416,
                 conf_threshold=0.5, nms_threshold=0.4, use_cuda=False):
        for path in (cfg_path, weights_path, names_path):
            if not Path(path).is_file():
                raise FileNotFoundError(
                    f"{path} bulunamadı. Önce 'python download_models.py' komutunu çalıştır."
                )

        self.labels = Path(names_path).read_text(encoding="utf-8").strip().splitlines()
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold

        if not hasattr(cv2.dnn, "readNetFromDarknet"):
            # OpenCV 5, Darknet modellerini okuma desteğini kaldırdı.
            raise RuntimeError(
                f"OpenCV {cv2.__version__} Darknet modellerini açamıyor. "
                "OpenCV 4 kur: pip install \"opencv-python>=4.5.4,<5\""
            )
        self.net = cv2.dnn.readNetFromDarknet(str(cfg_path), str(weights_path))
        if use_cuda:
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
        self.output_layers = self.net.getUnconnectedOutLayersNames()

        # Her sınıfa sabit, beyaz yazının okunacağı kadar koyu bir renk.
        rng = np.random.default_rng(42)
        self.colors = rng.integers(30, 190, size=(len(self.labels), 3)).tolist()

    def detect(self, image):
        """Bir BGR görüntüdeki nesneleri bulur ve Detection listesi döndürür."""
        h, w = image.shape[:2]
        blob = cv2.dnn.blobFromImage(image, 1 / 255.0, (self.input_size, self.input_size),
                                     swapRB=True, crop=False)
        self.net.setInput(blob)
        outputs = self.net.forward(self.output_layers)

        boxes, confidences, class_ids = [], [], []
        for output in outputs:
            for row in output:
                scores = row[5:]
                class_id = int(np.argmax(scores))
                confidence = float(scores[class_id])
                if confidence < self.conf_threshold:
                    continue
                # YOLO kutuyu merkez ve boyut olarak, görüntüye oranla verir.
                cx, cy, bw, bh = row[:4] * np.array([w, h, w, h])
                x, y = int(cx - bw / 2), int(cy - bh / 2)
                boxes.append([x, y, int(bw), int(bh)])
                confidences.append(confidence)
                class_ids.append(class_id)

        # Aynı nesne için üst üste binen kutulardan yalnızca en güvenilirini tut.
        keep = cv2.dnn.NMSBoxes(boxes, confidences, self.conf_threshold, self.nms_threshold)
        return [
            Detection(class_ids[i], self.labels[class_ids[i]], confidences[i], tuple(boxes[i]))
            for i in np.array(keep).flatten()
        ]

    def draw(self, image, detections):
        """Tespitleri görüntünün üzerine kutu ve etiket olarak çizer."""
        for det in detections:
            x, y, bw, bh = det.box
            color = self.colors[det.class_id]
            cv2.rectangle(image, (x, y), (x + bw, y + bh), color, 2)
            text = f"{det.label} {det.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            top = max(y, th + 6)
            cv2.rectangle(image, (x, top - th - 6), (x + tw + 6, top), color, -1)
            cv2.putText(image, text, (x + 3, top - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)
        return image
