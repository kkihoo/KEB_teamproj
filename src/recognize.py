import argparse
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

HANGUL = "보부다더도두어가거고구하호저조주라러버로루마머모무나너노누오서소수우"
CLASS_NAMES = [*"0123456789", "License_Plate", *HANGUL]
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv")


def enhance_contrast(image):
    l, a, b = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2LAB))
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def detect(model, image):
    return [
        {
            "bbox": box.xyxy[0].tolist(),
            "confidence": box.conf[0].item(),
            "class_name": CLASS_NAMES[int(box.cls[0].item())],
        }
        for result in model.predict(np.array(image), conf=0.4)
        for box in result.boxes
    ]


def classify_vehicle_type(prefix):
    try:
        number = int(prefix)
    except ValueError:
        return "알 수 없는 종류"
    if len(prefix) == 2:
        ranges = [(1, 69, "승용차"), (70, 79, "승합차"), (80, 97, "화물차"), (98, 99, "특수차")]
    else:
        ranges = [
            (100, 699, "승용차"),
            (700, 799, "승합차"),
            (800, 979, "화물차"),
            (980, 997, "특수차"),
            (998, 999, "긴급차"),
        ]
    for low, high, name in ranges:
        if low <= number <= high:
            return name
    return "알 수 없는 종류"


def merge_results(yolo_text, ocr_text):
    """Take digits from YOLO and the Hangul letter from YOLO, then from OCR.

    If that does not give a full plate number, return the longer raw text.
    """
    digits = "".join(c for c in yolo_text if c.isdigit())
    hangul = [c for c in yolo_text + ocr_text if c in HANGUL]
    if len(digits) in (6, 7):
        plate = digits[:-4] + "".join(hangul[:1]) + digits[-4:]
        if len(plate) >= 7:
            return plate
    return yolo_text if len(yolo_text) > len(ocr_text) else ocr_text


def read_plate(model, ocr, image):
    """Return (annotations, plate number), with None when no number was read."""
    annotations = detect(model, image)
    plates = [a["bbox"] for a in annotations if a["class_name"] == "License_Plate"]
    chars = [a for a in annotations if a["class_name"] != "License_Plate"]
    if not plates or not chars:
        return annotations, None

    chars.sort(key=lambda a: a["bbox"][0])
    yolo_text = "".join(a["class_name"] for a in chars)

    # shortcut: reads one plate per image, group characters by plate box to support more
    crop = enhance_contrast(np.array(image.crop(plates[-1])))
    lines = ocr.ocr(crop, cls=True)[0] or []
    ocr_text = "".join(c for line in lines for c in line[1][0] if c.isalnum())

    print("YOLO:", yolo_text, "| OCR:", ocr_text)
    plate = merge_results(yolo_text, ocr_text)
    return annotations, plate if len(plate) >= 7 else None


def draw(image, annotations, plate):
    image = image.copy()
    canvas = ImageDraw.Draw(image)
    for a in annotations:
        is_plate = a["class_name"] == "License_Plate"
        canvas.rectangle(a["bbox"], outline="blue" if is_plate else "red", width=3)
        if is_plate and plate:
            # Pillow's default font has no Hangul, so the image shows digits only
            digits = "".join(c for c in plate if c.isascii())
            x, y = a["bbox"][:2]
            canvas.text((x, y - 12), digits, fill="blue", font=ImageFont.load_default())
    return image


def report(plate):
    if plate:
        prefix = plate[:3] if len(plate) > 7 else plate[:2]
        print("차량 번호:", plate, "| 차량 종류:", classify_vehicle_type(prefix))
    else:
        print("유효한 차량 번호를 추출하지 못했습니다.")


def process_image(model, ocr, path):
    image = Image.open(path).convert("RGB")
    annotations, plate = read_plate(model, ocr, image)
    report(plate)
    draw(image, annotations, plate).show()


def process_video(model, ocr, path):
    cap = cv2.VideoCapture(path)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        annotations, plate = read_plate(model, ocr, image)
        report(plate)
        annotated = np.array(draw(image, annotations, plate))
        cv2.imshow("License plate", cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Read a Korean license plate.")
    parser.add_argument("input", help="image or video file")
    parser.add_argument("--weights", default="best.pt", help="fine-tuned YOLO weights")
    args = parser.parse_args()

    extension = os.path.splitext(args.input)[1].lower()
    if extension not in IMAGE_EXTENSIONS + VIDEO_EXTENSIONS:
        parser.error(f"unsupported file type: {extension}")
    if not os.path.exists(args.input):
        parser.error(f"file not found: {args.input}")

    from paddleocr import PaddleOCR
    from ultralytics import YOLO

    model = YOLO(args.weights)
    ocr = PaddleOCR(use_angle_cls=True, lang="korean")
    process = process_image if extension in IMAGE_EXTENSIONS else process_video
    process(model, ocr, args.input)


if __name__ == "__main__":
    main()
