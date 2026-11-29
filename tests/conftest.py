import sys
from pathlib import Path

# Testlerin proje kökündeki modülleri (yolo_detector, download_models) bulabilmesi için
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
