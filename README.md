# Korean license plate recognition

This project finds a Korean license plate in an image or video, reads the number, and tells the vehicle type from the leading digits.

It was a four-person team project in the K-Software Empowerment Bootcamp (KEB) at Inha University, from July 29 to August 21, 2024. We entered it in the K-Softvation Showcase. I led the team, cleaned the data, and designed and built the recognition models.

## How it works

```mermaid
flowchart LR
    A["Image or video frame"] --> B["YOLOv10s<br>plate, digits, Hangul"]
    B --> C["Sort characters<br>left to right"]
    B --> D["Crop plate<br>and raise contrast"]
    D --> E["PaddleOCR<br>Korean model"]
    C --> F["Merge"]
    E --> F
    F --> G["Plate number<br>and vehicle type"]
```

YOLO supplies the digits. The Hangul letter also comes from YOLO, and PaddleOCR fills it in when YOLO misses it.

## Choosing the detector

We fine-tuned YOLOv8 and YOLOv10 models for 300 epochs each. The medium models produced duplicate detections, so the choice came down to the two small ones.

| Model | mAP50 | mAP50-95 |
| --- | --- | --- |
| YOLOv8s | 0.994 | 0.825 |
| YOLOv10s | 0.993 | 0.822 |

These are averages over ten digits and the plate, measured on 115 validation images. The scores are nearly equal, but on the tilted plate below YOLOv8s missed the 6 and YOLOv10s found every digit. We chose YOLOv10s.

| YOLOv8s | YOLOv10s |
| --- | --- |
| ![YOLOv8s result with the digit 6 not detected](docs/images/yolov8s_sample.jpg) | ![YOLOv10s result with all seven digits detected](docs/images/yolov10s_sample.jpg) |

<details>
<summary>YOLOv10s training curves</summary>

![Loss, precision, recall and mAP curves for YOLOv10s over 300 epochs](docs/images/yolov10s_training.png)

</details>

## Fixing the Hangul letter

In the first version, YOLO detected only digits and a fine-tuned PP-OCRv3 model read the letter. The OCR model reached 0.9375 accuracy on validation data but often misread the letter in test images. We put this down to overfitting. In the web demo below, all seven digits are correct and the letter 가 is missing.

<img src="docs/images/web_demo.jpg" width="480" alt="Web demo output 1234568 for the plate 123가4568">

The final version adds 34 Hangul classes to YOLO, so one detector reads the whole plate. The pretrained PaddleOCR model is now only a backup for the letter.

## Data

| Model | Source | Train / validation / test |
| --- | --- | --- |
| YOLO (digits and plate) | [Roboflow Number Detection](https://universe.roboflow.com/university-of-toronto-xho85/numberdetection-eppfj) and 226 Korean plate images labeled by the team | 1,653 / 115 / 60 |
| PP-OCRv3 | [AI-Hub CCTV vehicle data](https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&dataSetSn=71573) | 30,000 / 3,000 / not recorded |

The training count includes rotated, sheared, and flipped copies of the Korean plate images.

## Run

```bash
pip install -r requirements.txt
python src/recognize.py car.jpg --weights best.pt
```

The trained weights, the datasets, and the web demo code are not in this repository, so you need your own YOLO weights with the class order in `src/recognize.py`. The tests run without weights:

```bash
python -m pytest tests
```

## Files

```text
src/recognize.py      final version
src/recognize_v1.py   first version with fine-tuned PP-OCRv3
src/train.py          YOLO training (validate.py and predict.py are next to it)
notebooks/            YOLOv10s training on Colab
docs/                 project report and slides (Korean)
```

## Limits

- We did not record the accuracy of the final version. The mAP values above are for the detector without Hangul classes.
- The detector has no class for 허, 배, 바, 사, 아, or 자, so rental, delivery, and commercial plates can depend on the raw OCR text.
- Images of about 400 × 400 pixels or smaller were hard to read.
- The report gives 0.8253 as the YOLOv10s mAP50-95. Its table was copied one row off, and the 0.822 here is the validator's own output.
