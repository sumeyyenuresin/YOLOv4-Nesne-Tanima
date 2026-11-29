"""YOLOv4 model dosyalarını (cfg, ağırlıklar ve COCO sınıf adları) models/ klasörüne indirir.

Kullanım:
    python download_models.py          # tam model + tiny model
    python download_models.py --tiny   # yalnızca tiny model (~23 MB)
"""

import argparse
import urllib.request
from pathlib import Path

DARKNET = "https://raw.githubusercontent.com/AlexeyAB/darknet/master"
RELEASES = "https://github.com/AlexeyAB/darknet/releases/download"

COMMON = {"coco.names": f"{DARKNET}/data/coco.names"}
FULL = {
    "yolov4.cfg": f"{DARKNET}/cfg/yolov4.cfg",
    "yolov4.weights": f"{RELEASES}/darknet_yolo_v3_optimal/yolov4.weights",  # ~245 MB
}
TINY = {
    "yolov4-tiny.cfg": f"{DARKNET}/cfg/yolov4-tiny.cfg",
    "yolov4-tiny.weights": f"{RELEASES}/darknet_yolo_v4_pre/yolov4-tiny.weights",  # ~23 MB
}


def download(name, url, folder, quiet=False):
    target = folder / name
    if target.exists():
        if not quiet:
            print(f"{name} zaten var, atlanıyor.")
        return

    last = [-1]

    def progress(blocks, block_size, total):
        if total > 0:
            percent = int(min(blocks * block_size / total, 1) * 100)
            if percent // 10 != last[0] // 10:  # her %10'da bir yaz
                last[0] = percent
                print(f"\r{name}: %{percent}", end="", flush=True)

    tmp = target.with_suffix(target.suffix + ".part")
    urllib.request.urlretrieve(url, tmp, reporthook=progress)
    tmp.rename(target)
    print(f"\r{name}: indirildi ({target.stat().st_size / 1e6:.1f} MB)")


def ensure_models(model="full"):
    """Downloads the files needed for "full" or "tiny" (if they are missing) and returns the
    models/ folder. Used by app.py so the demo can start without a manual download step."""
    folder = Path(__file__).parent / "models"
    folder.mkdir(exist_ok=True)
    for name, url in {**COMMON, **(TINY if model == "tiny" else FULL)}.items():
        download(name, url, folder, quiet=True)
    return folder


def main():
    parser = argparse.ArgumentParser(description="YOLOv4 model dosyalarını indir")
    parser.add_argument("--tiny", action="store_true", help="Yalnızca yolov4-tiny modelini indir")
    args = parser.parse_args()

    folder = Path(__file__).parent / "models"
    folder.mkdir(exist_ok=True)

    files = {**COMMON, **TINY} if args.tiny else {**COMMON, **FULL, **TINY}
    for name, url in files.items():
        download(name, url, folder)


if __name__ == "__main__":
    main()
