"""YOLOv4 nesne tespiti için web demosu (Gradio).

Yerelde çalıştırmak için:
    pip install -r requirements.txt gradio
    python app.py

Hugging Face Spaces üzerinde de aynı dosya çalışır; model dosyaları ilk açılışta indirilir.
"""

from collections import Counter
from functools import lru_cache
from pathlib import Path
import time

import cv2
import gradio as gr

from download_models import ensure_models
from yolo_detector import YoloDetector

ASSETS = Path(__file__).parent / "assets"
MODEL_FILES = {
    "YOLOv4-tiny (hızlı)": ("tiny", "yolov4-tiny.cfg", "yolov4-tiny.weights"),
    "YOLOv4 (daha doğru)": ("full", "yolov4.cfg", "yolov4.weights"),
}


@lru_cache(maxsize=2)
def get_detector(model_name):
    kind, cfg, weights = MODEL_FILES[model_name]
    folder = ensure_models(kind)
    return YoloDetector(folder / cfg, folder / weights, folder / "coco.names")


def detect(image, model_name, conf):
    if image is None:
        raise gr.Error("Önce bir resim yükle.")

    detector = get_detector(model_name)
    detector.conf_threshold = conf

    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    start = time.perf_counter()
    detections = detector.detect(bgr)
    elapsed = (time.perf_counter() - start) * 1000

    annotated = cv2.cvtColor(detector.draw(bgr, detections), cv2.COLOR_BGR2RGB)
    rows = [[d.label, round(d.confidence, 3), *d.box] for d in detections]
    counts = Counter(d.label for d in detections)
    found = ", ".join(f"{n} {label}" for label, n in counts.most_common()) or "nesne bulunamadı"
    summary = f"{len(detections)} nesne bulundu ({elapsed:.0f} ms): {found}"
    return annotated, summary, rows


with gr.Blocks(title="YOLOv4 Nesne Tanıma") as demo:
    gr.Markdown(
        "# YOLOv4 ile Nesne Tanıma\n"
        "Bir resim yükle; model COCO veri setindeki 80 sınıftan (insan, araba, köpek…) "
        "bulduklarını kutu içine alır. "
        "[Kaynak kod](https://github.com/sumeyyenuresin/YOLOv4-Nesne-Tanima)"
    )
    with gr.Row():
        with gr.Column():
            image_in = gr.Image(label="Resim", type="numpy")
            model_in = gr.Radio(list(MODEL_FILES), value="YOLOv4-tiny (hızlı)", label="Model")
            conf_in = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="En düşük güven skoru")
            button = gr.Button("Nesneleri bul", variant="primary")
        with gr.Column():
            image_out = gr.Image(label="Sonuç")
            summary_out = gr.Textbox(label="Özet")
            table_out = gr.Dataframe(
                headers=["sınıf", "güven", "x", "y", "genişlik", "yükseklik"], label="Tespitler"
            )

    button.click(detect, [image_in, model_in, conf_in], [image_out, summary_out, table_out])
    gr.Examples(
        [[str(ASSETS / "dog.jpg"), "YOLOv4-tiny (hızlı)", 0.5],
         [str(ASSETS / "person.jpg"), "YOLOv4 (daha doğru)", 0.5]],
        [image_in, model_in, conf_in],
    )


if __name__ == "__main__":
    demo.launch()
