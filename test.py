import json
import os

# Путь к JSON VIA
json_path = "via_valid.json"
# Папка для сохранения меток YOLO
output_dir = 'valid2/labels'
os.makedirs(output_dir, exist_ok=True)

# Фиксированные размеры изображений (ширина, высота)
IMG_WIDTH = 460
IMG_HEIGHT = 350

with open("via_valid.json") as f:
    data = json.load(f)

for img_id, img_data in data.items():
    if not isinstance(img_data, dict):
        continue

    filename = img_data["filename"]
    output_path = os.path.join("valid2/labels", os.path.splitext(filename)[0] + ".txt")

    with open(output_path, "w") as f_out:
        for region in img_data["regions"]:
            shape = region["shape_attributes"]

            # Обработка ПОЛИГОНОВ
            if shape["name"] == "polygon":
                all_x = shape["all_points_x"]  # Список X-координат точек
                all_y = shape["all_points_y"]  # Список Y-координат точек

                # Находим границы полигона
                x_min = min(all_x)
                x_max = max(all_x)
                y_min = min(all_y)
                y_max = max(all_y)

                # Вычисляем ширину и высоту bbox
                width = x_max - x_min
                height = y_max - y_min

                # Конвертация в YOLO-формат
                x_center = (x_min + width / 2) / IMG_WIDTH
                y_center = (y_min + height / 2) / IMG_HEIGHT
                width_norm = width / IMG_WIDTH
                height_norm = height / IMG_HEIGHT

                # Запись в файл (класс 0 для номерного знака)
                f_out.write(f"0 {x_center:.6f} {y_center:.6f} {width_norm:.6f} {height_norm:.6f}\n")
            else:
                print(f"Пропущен объект типа '{shape['name']}' в {filename}")