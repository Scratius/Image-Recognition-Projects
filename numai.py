import os
import tkinter as tk
from tkinter import Canvas, Button, Label
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import tensorflow as tf

# --- Константы и глобальные переменные ---
MODEL_FILENAME = 'mnist_model.h5'
CANVAS_WIDTH = 280
CANVAS_HEIGHT = 280

# --- Функции для обучения модели ---

def train_and_save_model():
    """
    Обучает модель на наборе данных MNIST и сохраняет ее в файл.
    """
    print("Начало процесса обучения модели...")
    
    # 1. Загрузка и предварительная обработка данных MNIST
    print("Загрузка данных MNIST...")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    # Изменение формы данных для соответствия входу модели CNN и нормализация
    x_train = x_train.reshape(x_train.shape[0], 28, 28, 1).astype('float32') / 255
    x_test = x_test.reshape(x_test.shape[0], 28, 28, 1).astype('float32') / 255

    # Преобразование меток в категориальный формат (one-hot encoding)
    y_train = tf.keras.utils.to_categorical(y_train, 10)
    y_test = tf.keras.utils.to_categorical(y_test, 10)

    # 2. Создание модели CNN
    print("Создание архитектуры нейронной сети...")
    model = tf.keras.models.Sequential([
        tf.keras.layers.Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 1)),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(10, activation='softmax')
    ])

    # 3. Компиляция модели
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    # 4. Обучение модели
    print("Обучение модели... (Это может занять несколько минут)")
    model.fit(x_train, y_train,
              batch_size=128,
              epochs=10,
              verbose=1,
              validation_data=(x_test, y_test))

    # 5. Сохранение модели
    print(f"Сохранение модели в файл: {MODEL_FILENAME}")
    model.save(MODEL_FILENAME)
    print("Модель успешно обучена и сохранена.")
    return model

# --- Класс графического интерфейса ---

class DigitRecognizerApp:
    def __init__(self, root, model):
        self.root = root
        self.model = model
        self.root.title("Распознавание рукописных цифр")

        # Создание холста для рисования
        self.canvas = Canvas(root, width=CANVAS_WIDTH, height=CANVAS_HEIGHT, bg="white", cursor="cross")
        self.canvas.pack(pady=10)
        self.canvas.bind("<B1-Motion>", self.paint)

        # Создание кнопок
        button_frame = tk.Frame(root)
        self.recognize_button = Button(button_frame, text="Распознать", command=self.recognize_digit, width=15)
        self.recognize_button.pack(side=tk.LEFT, padx=10)

        self.clear_button = Button(button_frame, text="Очистить", command=self.clear_canvas, width=15)
        self.clear_button.pack(side=tk.LEFT, padx=10)
        button_frame.pack(pady=5)

        # Создание метки для отображения результата
        self.result_label = Label(root, text="Нарисуйте цифру и нажмите 'Распознать'", font=("Helvetica", 16))
        self.result_label.pack(pady=10)

        # Инициализация изображения для рисования
        self.image = Image.new("L", (CANVAS_WIDTH, CANVAS_HEIGHT), "white")
        self.draw = ImageDraw.Draw(self.image)

    def paint(self, event):
        """Обработчик события рисования на холсте."""
        brush_width = 20
        x1, y1 = (event.x - brush_width/2), (event.y - brush_width/2)
        x2, y2 = (event.x + brush_width/2), (event.y + brush_width/2)
        # Рисуем на холсте для пользователя
        self.canvas.create_oval(x1, y1, x2, y2, fill="black", outline="black")
        # Рисуем на изображении в памяти для модели
        self.draw.ellipse([x1, y1, x2, y2], fill="black", outline="black")

    def recognize_digit(self):
        """Распознает цифру, нарисованную на холсте."""
        # 1. Предварительная обработка изображения
        # Изменение размера до 28x28, как в обучающих данных
        img = self.image.resize((28, 28), Image.Resampling.LANCZOS)
        # Инвертирование цветов (модель обучалась на белых цифрах на черном фоне)
        img = ImageOps.invert(img)
        # Преобразование в массив numpy и нормализация
        img_array = np.array(img).reshape(1, 28, 28, 1).astype('float32') / 255.0

        # 2. Предсказание с помощью модели
        prediction = self.model.predict(img_array)
        predicted_digit = np.argmax(prediction)
        confidence = np.max(prediction)

        # 3. Отображение результата
        self.result_label.config(text=f'Предсказанная цифра: {predicted_digit} (Уверенность: {confidence:.2f})')

    def clear_canvas(self):
        """Очищает холст и изображение в памяти."""
        self.canvas.delete("all")
        self.draw.rectangle([0, 0, CANVAS_WIDTH, CANVAS_HEIGHT], fill="white")
        self.result_label.config(text="Нарисуйте цифру и нажмите 'Распознать'")

# --- Основной блок выполнения ---

if __name__ == "__main__":
    # Проверяем, существует ли обученная модель
    if not os.path.exists(MODEL_FILENAME):
        print(f"Файл модели '{MODEL_FILENAME}' не найден.")
        # Если нет, обучаем и сохраняем ее
        model = train_and_save_model()
    else:
        # Если да, просто загружаем ее
        print(f"Загрузка существующей модели из файла '{MODEL_FILENAME}'...")
        try:
            model = tf.keras.models.load_model(MODEL_FILENAME)
            print("Модель успешно загружена.")
        except Exception as e:
            print(f"Ошибка при загрузке модели: {e}")
            print("Попробуем переобучить модель.")
            model = train_and_save_model()
            
    # Запускаем приложение с графическим интерфейсом
    root = tk.Tk()
    app = DigitRecognizerApp(root, model)
    root.mainloop()