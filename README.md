# YOLOv4 ile Nesne Tanıma 🎯

**YOLOv4** ve OpenCV'nin DNN modülüyle resim, video ve webcam üzerinde gerçek zamanlı nesne tespiti.
COCO veri setindeki 80 nesne sınıfını (insan, araba, köpek, bisiklet…) tanır. PyTorch ya da Darknet kurmaya gerek yoktur; yalnızca OpenCV ve NumPy yeterli.

*Real-time object detection on images, videos and webcam with YOLOv4 and OpenCV DNN.*

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![YOLOv4](https://img.shields.io/badge/YOLOv4-COCO-00FFFF)
[![tests](https://github.com/sumeyyenuresin/YOLOv4-Nesne-Tanima/actions/workflows/tests.yml/badge.svg)](https://github.com/sumeyyenuresin/YOLOv4-Nesne-Tanima/actions/workflows/tests.yml)

![Tespit örnekleri](assets/demo.jpg)

## 🚀 Kurulum

```bash
git clone https://github.com/sumeyyenuresin/YOLOv4-Nesne-Tanima.git
cd YOLOv4-Nesne-Tanima
pip install -r requirements.txt
python download_models.py          # tam model (~245 MB) + tiny model (~23 MB)
```

Sadece hızlı modeli istiyorsan: `python download_models.py --tiny`

> **Not:** OpenCV 5, Darknet modellerini (YOLOv4) okuma desteğini kaldırdı.
> Bu yüzden `requirements.txt` OpenCV 4 sürümünü kurar.

## 🌐 Web demosu

`app.py`, Gradio ile tarayıcıda çalışan bir arayüz açar: resim yükle, model seç, sonucu ve tespit tablosunu gör.

```bash
pip install gradio
python app.py   # http://127.0.0.1:7860
```

Aynı uygulama Hugging Face Spaces'te de çalışır. `main` dalına her push'ta
`.github/workflows/deploy-space.yml` demoyu Space'e otomatik gönderir (kurulum için dosyanın başındaki nota bak).

## ▶️ Kullanım

```bash
# Resim: sonuç assets/dog_tespit.jpg olarak kaydedilir
python detect.py --image assets/dog.jpg

# Video: sonucu dosyaya kaydet
python detect.py --video trafik.mp4 --output sonuc.mp4

# Webcam, hızlı model ile (çıkmak için q)
python detect.py --webcam --model tiny
```

| Seçenek | Açıklama | Varsayılan |
|---|---|---|
| `--model full` / `tiny` | `full` daha doğru, `tiny` yaklaşık 10 kat daha hızlı | `full` |
| `--conf` | Bu güven skorunun altındaki tespitler gösterilmez | `0.5` |
| `--nms` | Üst üste binen kutuları eleme eşiği | `0.4` |
| `--output` | Sonucun kaydedileceği dosya | — |
| `--no-show` | Pencere açmadan çalış (sunucuda çalıştırırken) | — |
| `--cuda` | CUDA destekli OpenCV ile GPU kullan | — |

Örnek çıktı:

```text
$ python detect.py --image assets/person.jpg
3 nesne bulundu (1587 ms): 1 person, 1 dog, 1 horse
  person          1.00  kutu=(191, 96, 82, 275)
  dog             0.99  kutu=(60, 263, 142, 82)
  horse           0.99  kutu=(407, 138, 191, 207)
```

## 📊 Tam model ve tiny model

`assets/dog.jpg` üzerinde, CPU'da:

| Model | Süre | Bulunanlar |
|---|---|---|
| YOLOv4 | ~1700 ms | köpek 0.99, bisiklet 0.99, kamyonet 0.91 |
| YOLOv4-tiny | ~180 ms | köpek 0.87, kamyonet 0.81, bisiklet 0.61 |

Tiny model webcam gibi gerçek zamanlı işler için, tam model ise doğruluğun önemli olduğu durumlar için uygundur.

## ⚙️ Nasıl çalışıyor?

1. Görüntü 416×416 boyutuna getirilip 0–1 aralığına normalize edilir (`blobFromImage`).
2. YOLOv4 ağı üç farklı ölçekte kutu tahminleri üretir.
3. Güven skoru `--conf` eşiğinin altındaki tahminler atılır.
4. **Non-Maximum Suppression (NMS)** ile aynı nesne için üst üste binen kutulardan yalnızca en güvenilir olanı tutulur.
5. Kalan kutular sınıf adı ve skoruyla görüntüye çizilir.

| Dosya | Görevi |
|---|---|
| `yolo_detector.py` | Modeli yükleyen, tespit yapan ve kutuları çizen `YoloDetector` sınıfı |
| `detect.py` | Resim, video ve webcam için komut satırı aracı |
| `download_models.py` | Model dosyalarını `models/` klasörüne indirir |
| `app.py` | Gradio web demosu |
| `tests/` | pytest testleri (GitHub Actions'ta Python 3.10 ve 3.12 ile çalışır) |

## 🧪 Testler

```bash
pip install pytest
pytest -v
```

Testler hızlı olması için YOLOv4-tiny modelini kullanır; model yoksa ilk çalıştırmada indirilir.

## 📚 Kaynaklar

- Bochkovskiy, Wang ve Liao, [YOLOv4: Optimal Speed and Accuracy of Object Detection](https://arxiv.org/abs/2004.10934) (2020)
- Model dosyaları ve örnek görseller: [AlexeyAB/darknet](https://github.com/AlexeyAB/darknet)
