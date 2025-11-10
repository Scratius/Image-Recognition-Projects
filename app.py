import gradio as gr
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# --- 1. ЗАГРУЗКА МОДЕЛИ ---
# (Этот блок остается без изменений)
try:
    model = tf.keras.models.load_model('cats_vs_dogs_model.h5')
except OSError:
    print("Ошибка: Файл модели 'cats_vs_dogs_model.h5' не найден.")
    exit()


# =======================================================================
# --- 2. ОБНОВЛЕННАЯ ФУНКЦИЯ ПРЕДСКАЗАНИЯ ---
# =======================================================================

def predict_image(input_img):
    """
    Принимает изображение, обрабатывает его и возвращает словарь с вероятностями,
    либо сообщение о неуверенности, если результат неоднозначен.
    """
    # Подготовка изображения (остается без изменений)
    img_array = np.array(input_img)
    img_resized = tf.image.resize(img_array, [150, 150])
    img_batch = np.expand_dims(img_resized, axis=0)
    img_normalized = img_batch / 255.0
    
    # Делаем предсказание
    prediction = model.predict(img_normalized)
    score = prediction[0][0]
    
    # --- НОВАЯ ЛОГИКА С ПОРОГОМ УВЕРЕННОСТИ ---
    
    # Устанавливаем порог. Например, 0.8.
    # Это значит, что мы считаем результат достоверным, только если
    # уверенность в одном из классов превышает 80%.
    CONFIDENCE_THRESHOLD_UPPER = 0.80  # Порог для собаки
    CONFIDENCE_THRESHOLD_LOWER = 0.20  # Порог для кота
    
    if score > CONFIDENCE_THRESHOLD_UPPER:
        # Модель уверена, что это собака
        confidences = {'Собака': float(score), 'Кот': 1 - float(score)}
        return confidences
    elif score < CONFIDENCE_THRESHOLD_LOWER:
        # Модель уверена, что это кот
        confidences = {'Собака': float(score), 'Кот': 1 - float(score)}
        return confidences
    else:
        # Модель НЕ уверена. Результат находится в "серой зоне".
        # Возвращаем специальный словарь для отображения.
        # Эмодзи отлично помогают визуально выделить этот случай.
        return {"🤔 На изображении нет кота или собаки": 1.0}


# --- 3. СОЗДАНИЕ ИНТЕРФЕЙСА GRADIO ---
# (Этот блок остается без изменений, можно оставить любую тему)

theme = gr.themes.Soft(primary_hue=gr.themes.colors.blue) # Оставим синюю тему

iface = gr.Interface(
    fn=predict_image,
    inputs=gr.Image(type="pil", label="Загрузите изображение"),
    # Увеличим num_top_classes до 3 на случай, если вернется 3 класса
    outputs=gr.Label(num_top_classes=3, label="Результат предсказания"),
    theme=theme,
    title="Распознавание Котов и Собак 🐈🐕",
    description="Загрузите изображение, чтобы нейронная сеть определила, кто на нем: кот или собака.",
    article="<p style='text-align: center'>Сделано с помощью Python и Gradio</p>",
    examples=[
        ["examples/cat_example.jpg"],
        ["examples/dog_example.jpg"],
        ["examples/other_example.jpg"] # Можно добавить пример с чем-то другим
    ]
)

# --- 4. ЗАПУСК ПРИЛОЖЕНИЯ ---
# (Этот блок остается без изменений)
if __name__ == "__main__":
    if not os.path.exists("examples"):
        os.makedirs("examples")
    iface.launch()