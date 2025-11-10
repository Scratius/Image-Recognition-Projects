# predict.py

import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import sys

# Загружаем обученную модель
model = tf.keras.models.load_model('cats_vs_dogs_model.h5')

# Функция для подготовки изображения
def prepare_image(img_path):
    img = image.load_img(img_path, target_size=(150, 150))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) # Превращаем в батч из 1 картинки
    img_array /= 255.0 # Нормализуем, как при обучении
    return img_array

# Проверяем, был ли передан путь к файлу
if len(sys.argv) < 2:
    print("Использование: python predict.py <путь_к_изображению>")
    sys.exit(1)

# Путь к изображению из аргументов командной строки
image_path = sys.argv[1]

# Подготовка изображения
prepared_image = prepare_image(image_path)

# Распознавание
prediction = model.predict(prepared_image)

# Вывод результата
# train_generator.class_indices покажет, какой класс к какому индексу относится
# Обычно 'cats' -> 0, 'dogs' -> 1
print(f"Путь к файлу: {image_path}")
print(f"Результат sigmoid: {prediction[0][0]}")

if prediction[0][0] < 0.5:
    print("Предсказание: Это КОТ!")
else:
    print("Предсказание: Это СОБАКА!")