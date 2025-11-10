import os
from PIL import Image
from tqdm import tqdm

# Путь к вашей папке с обучающими данными
data_dir = 'cats_vs_dogs/train'

# Список папок с классами
image_classes = ['cats', 'dogs']

num_deleted_files = 0

for class_name in image_classes:
    class_path = os.path.join(data_dir, class_name)
    print(f"Проверка папки: {class_path}")

    if not os.path.isdir(class_path):
        print(f"Папка не найдена: {class_path}. Пропускаем.")
        continue

    # Используем tqdm для отображения прогресса
    for filename in tqdm(os.listdir(class_path)):
        try:
            # Полный путь к файлу
            filepath = os.path.join(class_path, filename)

            # Проверяем, что это файл, а не папка
            if os.path.isdir(filepath):
                continue

            # Пытаемся открыть изображение
            img = Image.open(filepath)
            # Проверяем целостность данных изображения
            img.verify()

        except (IOError, SyntaxError, Image.UnidentifiedImageError) as e:
            print(f"\nНайден поврежденный файл: {filepath}")
            # Удаляем поврежденный файл
            try:
                os.remove(filepath)
                print(f"Файл удален: {filepath}")
                num_deleted_files += 1
            except OSError as remove_error:
                print(f"Не удалось удалить файл {filepath}: {remove_error}")


print(f"\nПроверка завершена. Всего удалено поврежденных файлов: {num_deleted_files}")

# Одна из частых причин - системный файл Thumbs.db в Windows
# Проверим его наличие и удалим, если он есть
for class_name in image_classes:
    thumbs_db_path = os.path.join(data_dir, class_name, 'Thumbs.db')
    if os.path.exists(thumbs_db_path):
        try:
            os.remove(thumbs_db_path)
            print(f"Удален системный файл: {thumbs_db_path}")
        except OSError as e:
            print(f"Не удалось удалить Thumbs.db: {e}")