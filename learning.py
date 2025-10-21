# Фреймворк для глибинного навчання
import tensorflow as tf
# Підмодулі keras для створення моделі
from tensorflow.keras import layers, models, datasets
# Для аугментації зображень
from tensorflow.keras.preprocessing.image import ImageDataGenerator
# Для візуалізації
import matplotlib.pyplot as plt

# Завантаження датасету (даних) для навчання CIFAR-10
# 50 000 train + 10 000 test
(X_train, y_train), (X_test, y_test) = datasets.cifar10.load_data() # Кортеж набору даних

# Нормалізація зображень (перетворення значення пікселів з 0-255 в 0.0-1.0)
X_train, X_test = X_train / 255.0; X_test / 255.0 # Замінює запис двох рядків

# # Список назв класів зображень (назв об'єктів)
# class_names = [
#     'літак', 'автомобіль', 'птах', 'кіт', 'олень', 'собака', 'жаба', 'кінь', 'корабель', 'вантажівка'
# ]

from main import class_names

# Перевірка прикладів з набору даних для навчання
# Розмір сітки зображення
plt.figure(figsize=(8, 8))
for i in range(9):
    plt.subplot(3, 3, i + 1) # Сітка зображень 3x3
    plt.imshow(X_train[i]) # Показ зображення
    plt.title(class_names[int(y_train[i])])
    plt.axis('off') # Прибирання осей
plt.show() # Виведення зображення

# Створення генератора для аукментації зображень
datagen = ImageDataGenerator(
    rotation_range=15, # Випадкове повертання до 15 градусів у різні боки
    width_shift_range=0.1, # Зсув горизонтальний
    height_shift_range=0.1, # Зсув вертикальний
    horizontal_flip=True,  # Горизонтальні відображення зображень
)

# Підготовка генератора на навчальних даних
datagen.fit(X_train)

# Побудова покращеної моделі CNN
model = models.Sequential([
    # ==== Block 1 ===
    # Перший згортковий шар
    layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(32, 32, 3)), # Перший шар, конвертує 2D-зображення 32х32 (він отримує зображення)
    # Нормалізація для стабільного навчання (2-й шар)
    layers.BatchNormalization(),
    #---
    # Другий згортковий шар
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'), # Кількість фільтрів така ж як і в першому шарі
    layers.BatchNormalization(),
    #---
    # Зменшення розміру зображення вдвічі
    layers.MaxPooling2D((2, 2)), # Зменшуємо зображення по вертикалі і горизонталі в два рази
    # Випадкове вимкнення 25% нейронів (проти перенавчання)
    layers.Dropout(0.25),

    # === Block 2 ===
    # 3-й згортковий шар
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'), # Перший шар, конвертує 2D-зображення 32х32 (він отримує зображення)
    # Нормалізація для стабільного навчання (2-й шар)
    layers.BatchNormalization(),
    #---
    # 4-й згортковий шар
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'), # Кількість фільтрів 64
    layers.BatchNormalization(),
    #---
    # Зменшення розміру зображення вдвічі
    layers.MaxPooling2D((2, 2)), # Зменшуємо зображення по вертикалі і горизонталі в два рази
    # Випадкове вимкнення 25% нейронів (проти перенавчання)
    layers.Dropout(0.25),

    # === Block 3 ===
    # 5-й згортковий шар
    layers.Conv2D(128, (3, 3), activation='relu', padding='same'), # Кількість фільтрів 128
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.4), # Відкидаємо 40% нейронів

    # === Пов'язані шари ===
    # Перетворення 3D даних в 1D вектор
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5), # Випадкове вимкнення 50% нейронів
    # Вихідний шар 10 класів (назв об'єктів)
    layers.Dense(10, activation='softmax'),

])

# Компіляція моделі
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy', # функція втрат для багатокласової класифікації
    metrics=['accuracy'], # Параметр, що відстежує точність під час навчання
)

# Навчання моделі з використанням аргументації
history = model.fit(
    datagen.flow(X_train, y_train, batch_size=64), # Передаємо дані для навчання, збільшення кількості і різноманітності варіантів навчання
    epochs=25,
    validation_data=(X_test, y_test),
)

# Оцінка точності
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=2)
print(f'\nТочність моделі на тестових даних: {test_acc:.2%}')
print(f'\nВтрати на тестових даних: {test_loss:.2%}')

# Графік точності
plt.figure(figsize=(6, 4))
# Точність при навчанні
plt.plot(history.history['accuracy'], label='Тренування')
# Точність на тестових даних
plt.plot(history.history['val_accuracy'], label='Валідація')
plt.xlabel('Епоха')
plt.ylabel('Точність')
plt.legend()
plt.title('Динаміка навчання моделі')
plt.show()

# Збереження моделі
# MODEL_PATH = 'model.h5'
from main import MODEL_PATH
model.save(MODEL_PATH)

# Збереження даних для навчання
import numpy as np
np.save('X_train.npy', X_train)
np.save('X_test.npy', X_test)
np.save('y_train.npy', y_train)
np.save('y_test.npy', y_test)

# Збереження історії навчання
import json
with open('history.json', 'w') as f:
    json.dump(history.history, f)



