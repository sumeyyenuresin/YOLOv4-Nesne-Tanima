"""YOLOv4 ile resim, video veya webcam üzerinde nesne tespiti.

Örnekler:
    python detect.py --image assets/dog.jpg
    python detect.py --video trafik.mp4 --output sonuc.mp4
    python detect.py --webcam --model tiny
"""

import argparse
import time
from collections import Counter
from pathlib import Path

import cv2

from yolo_detector import YoloDetector

MODELS = {
    "full": ("models/yolov4.cfg", "models/yolov4.weights", 416),
    "tiny": ("models/yolov4-tiny.cfg", "models/yolov4-tiny.weights", 416),
}


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv4 ile nesne tespiti")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="Resim dosyasının yolu")
    source.add_argument("--video", help="Video dosyasının yolu")
    source.add_argument("--webcam", action="store_true", help="Bilgisayar kamerasını kullan")
    parser.add_argument("--model", choices=MODELS, default="full",
                        help="full: daha doğru, tiny: çok daha hızlı (varsayılan: full)")
    parser.add_argument("--conf", type=float, default=0.5, help="En düşük güven skoru (0-1)")
    parser.add_argument("--nms", type=float, default=0.4, help="NMS eşiği (0-1)")
    parser.add_argument("--output", help="Sonucu bu dosyaya kaydet")
    parser.add_argument("--no-show", action="store_true", help="Pencere açmadan çalış")
    parser.add_argument("--cuda", action="store_true", help="CUDA destekli OpenCV ile GPU kullan")
    return parser.parse_args()


def summarize(detections):
    counts = Counter(d.label for d in detections)
    return ", ".join(f"{n} {label}" for label, n in counts.most_common()) or "nesne bulunamadı"


def run_image(detector, args):
    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Resim okunamadı: {args.image}")

    start = time.perf_counter()
    detections = detector.detect(image)
    elapsed = (time.perf_counter() - start) * 1000
    print(f"{len(detections)} nesne bulundu ({elapsed:.0f} ms): {summarize(detections)}")
    for d in detections:
        print(f"  {d.label:<15} {d.confidence:.2f}  kutu={d.box}")

    detector.draw(image, detections)
    output = args.output or str(Path(args.image).with_name(Path(args.image).stem + "_tespit.jpg"))
    cv2.imwrite(output, image)
    print(f"Sonuç kaydedildi: {output}")

    if not args.no_show:
        cv2.imshow("YOLOv4", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_stream(detector, args):
    cap = cv2.VideoCapture(0 if args.webcam else args.video)
    if not cap.isOpened():
        raise SystemExit("Video kaynağı açılamadı.")

    writer = None
    if args.output:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    frames, start = 0, time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        detections = detector.detect(frame)
        detector.draw(frame, detections)

        frames += 1
        fps = frames / (time.perf_counter() - start)
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 0), 2, cv2.LINE_AA)

        if writer:
            writer.write(frame)
        if not args.no_show:
            cv2.imshow("YOLOv4 - cikmak icin q", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()
        print(f"Sonuç kaydedildi: {args.output}")
    if not args.no_show:
        cv2.destroyAllWindows()
    print(f"{frames} kare işlendi, ortalama {frames / (time.perf_counter() - start):.1f} FPS")


def main():
    args = parse_args()
    cfg, weights, size = MODELS[args.model]
    detector = YoloDetector(cfg, weights, "models/coco.names", input_size=size,
                            conf_threshold=args.conf, nms_threshold=args.nms, use_cuda=args.cuda)
    if args.image:
        run_image(detector, args)
    else:
        run_stream(detector, args)


if __name__ == "__main__":
    main()
