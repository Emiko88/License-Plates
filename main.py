from ultralytics import YOLO
import cv2
import numpy as np
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import os
import re

# Настройка окружения для работы на CPU
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # Явно отключаем CUDA
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'  # Отключаем предупреждения
torch.set_num_threads(4)  # Оптимизация для CPU

def train_model():
    model = YOLO("yolov8n.pt")
    model.train(
        data="data.yaml",
        epochs=100,
        batch=8,
        imgsz=640,
        device="cpu",
        name="russian_plate_detector"
    )

def init_models():
    """Инициализация моделей с обработкой предупреждений"""
    # Подавление предупреждений HuggingFace
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'

    print("Загрузка детектора номеров...")
    detector = YOLO("runs/detect/russian_plate_detector2/weights/best.pt")

    print("Загрузка TROCR модели...")
    processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-stage1")
    model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-stage1")

    return detector, processor, model

def preprocess_plate(plate_img):
    """Улучшенная предобработка изображения"""
    # Конвертация в grayscale
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)

    # Увеличение контраста
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    contrast = clahe.apply(gray)

    # Бинаризация
    _, binary = cv2.threshold(contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Удаление шумов
    denoised = cv2.medianBlur(binary, 3)

    # Масштабирование
    scaled = cv2.resize(denoised, (256, 64), interpolation=cv2.INTER_CUBIC)

    # Конвертация в 3-канальное изображение
    return cv2.cvtColor(scaled, cv2.COLOR_GRAY2RGB)

def recognize_with_trocr(plate_img, processor, model):
    """Улучшенное распознавание текста"""
    try:
        # Конвертация в PIL Image
        pil_img = Image.fromarray(plate_img)

        # Подготовка изображения
        pixel_values = processor(images=pil_img, return_tensors="pt").pixel_values

        # Генерация текста
        generated_ids = model.generate(pixel_values)
        return processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    except Exception as e:
        print(f"Ошибка распознавания: {str(e)[:100]}...")
        return ""

def clean_text(text):
    """Улучшенная очистка текста"""
    russian_letters = 'АВЕКМНОРСТУХ'
    # Удаляем все символы, кроме русских букв и цифр
    cleaned = re.sub(f'[^{russian_letters}0-9]', '', text.upper())

    # Основные шаблоны российских номеров
    patterns = [
        r'^[АВЕКМНОРСТУХ]\d{3}[АВЕКМНОРСТУХ]{2}\d{2,3}$',  # Стандартный
        r'^[АВЕКМНОРСТУХ]{2}\d{3}\d{2,3}$',  # Такси
        r'^\d{4}[АВЕКМНОРСТУХ]{2}\d{2,3}$'  # Прицепы
    ]

    # Если номер соответствует шаблону, возвращаем его
    if any(re.match(p, cleaned) for p in patterns):
        return cleaned

    # Иначе пытаемся исправить (пример простой коррекции)
    if len(cleaned) == 8 and cleaned[1:4].isdigit():
        return f"{cleaned[0]}{cleaned[1:4]}{cleaned[4:6]}{cleaned[6:8]}"

    return cleaned if len(cleaned) >= 5 else "Не распознано"

def visualize_plates(image_path, output_path="result.jpg"):
    """Улучшенная визуализация результатов"""
    # Инициализация моделей
    detector, processor, trocr_model = init_models()

    # Загрузка изображения
    image = cv2.imread(image_path)
    if image is None:
        print(f"Ошибка: не удалось загрузить изображение {image_path}")
        return

    # Детекция номеров
    results = detector(image, device="cpu")

    # Обработка каждого обнаруженного номера
    for i, box in enumerate(results[0].boxes.xyxy):
        x1, y1, x2, y2 = map(int, box)
        plate_img = image[y1:y2, x1:x2]

        # Предварительная обработка
        processed = preprocess_plate(plate_img)

        # Распознавание текста
        plate_text = recognize_with_trocr(processed, processor, trocr_model)
        plate_text = clean_text(plate_text)

        # Визуализация
        color = (0, 255, 0) if plate_text != "Не распознано" else (0, 0, 255)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        font = cv2.FONT_HERSHEY_SIMPLEX
        (text_w, text_h), _ = cv2.getTextSize(plate_text, font, 0.8, 2)

        # Фон для текста
        cv2.rectangle(image, (x1, y1 - text_h - 20),
                      (x1 + text_w + 10, y1 - 10), color, -1)
        cv2.putText(image, plate_text, (x1 + 5, y1 - 15),
                    font, 0.8, (255, 255, 255), 2)

        # Сохранение результата
    cv2.imwrite(output_path, image)
    print(f"Результат сохранен в: {output_path}")

    # Попытка отображения
    try:
        cv2.imshow("Результат", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except:
        if os.name == 'nt':
            os.startfile(output_path)


if __name__ == "__main__":
    print("Запуск обработки...")
    visualize_plates("car1.jpg", "detected_plate.jpg")