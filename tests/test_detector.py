"""YoloDetector testleri. Hızlı olması için yolov4-tiny modeli kullanılır."""

from pathlib import Path

import cv2
import pytest

from download_models import ensure_models
from yolo_detector import Detection, YoloDetector

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def detector():
    folder = ensure_models("tiny")
    return YoloDetector(folder / "yolov4-tiny.cfg", folder / "yolov4-tiny.weights",
                        folder / "coco.names", conf_threshold=0.5)


def test_finds_expected_objects(detector):
    image = cv2.imread(str(ROOT / "assets" / "dog.jpg"))
    labels = {d.label for d in detector.detect(image)}
    assert {"dog", "bicycle"} <= labels


def test_detections_are_valid(detector):
    image = cv2.imread(str(ROOT / "assets" / "person.jpg"))
    h, w = image.shape[:2]
    detections = detector.detect(image)

    assert detections, "en az bir nesne bulunmalı"
    for d in detections:
        assert isinstance(d, Detection)
        assert 0.5 <= d.confidence <= 1.0
        x, y, bw, bh = d.box
        assert bw > 0 and bh > 0
        assert -bw < x < w and -bh < y < h


def test_higher_threshold_returns_fewer_detections(detector):
    image = cv2.imread(str(ROOT / "assets" / "dog.jpg"))
    detector.conf_threshold = 0.3
    low = len(detector.detect(image))
    detector.conf_threshold = 0.9
    high = len(detector.detect(image))
    detector.conf_threshold = 0.5
    assert high <= low


def test_draw_keeps_image_shape(detector):
    image = cv2.imread(str(ROOT / "assets" / "dog.jpg"))
    out = detector.draw(image.copy(), detector.detect(image))
    assert out.shape == image.shape


def test_missing_model_file_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_models.py"):
        YoloDetector(tmp_path / "x.cfg", tmp_path / "x.weights", tmp_path / "x.names")


def test_opencv_without_darknet_gives_clear_error(monkeypatch):
    folder = ensure_models("tiny")
    monkeypatch.delattr(cv2.dnn, "readNetFromDarknet")
    with pytest.raises(RuntimeError, match="OpenCV 4"):
        YoloDetector(folder / "yolov4-tiny.cfg", folder / "yolov4-tiny.weights",
                     folder / "coco.names")
