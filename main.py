import os
from tensorflow.keras import models
from tensorflow.keras.models import load_model
import tkinter as tk
from PIL import Image, ImageTk
from tkinter import *
from tkinterdnd2 import DND_FILES, TkinterDnD
import numpy as np

# Глобальні змінні
FILE_PATH = ''
LOADED_IMAGE = None
model = None
class_name = None


def display_image(image):
    global label
    photo = ImageTk.PhotoImage(image)
    label.config(image=photo)
    label.image = photo  # Keep reference

def handle_drop(event):
    global FILE_PATH, LOADED_IMAGE
    # event.data contains the path(s) of the dropped files
    files = root.tk.splitlist(event.data)
    for file_path in files:
        if file_path.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp')):
            print(f"Image file dropped: {file_path}")
            FILE_PATH = file_path
            # print(f"FilePath: {FILE_PATH}")
            load_image(file_path)
            # print(f"In `handle_drop`: {FILE_PATH}")
            # LOADED_IMAGE = Image.open(FILE_PATH)
            # print(type(LOADED_IMAGE))
            # display_image(LOADED_IMAGE)
        else:
            print("Please drop an image file.")

def load_image(path):
    global label # Global label to display image
    global LOADED_IMAGE
    global label_text # Global label to display model working result
    from PIL import Image, ImageTk
    img = Image.open(path)
    img = img.resize((200, 200))
    LOADED_IMAGE = img
    photo = ImageTk.PhotoImage(img)
    label.config(image=photo)
    label.image = photo  # Keep reference
    if FILE_PATH != "":
        label_text.AutoSize = False
        # label_text.config(text=f"Predicted: {FILE_PATH}")
        label_text.config(text="Please press `Predict` to start")

def predict_image():
    global LOADED_IMAGE, model
    print("`Predict` button is pressed.")
    print(f"LOADED_IMAGE: {LOADED_IMAGE}")
    print(f"model: {model}")
    if LOADED_IMAGE is not None and model is not None:
        global class_name
        # Convert PIL image to numpy array
        img_array = np.array(LOADED_IMAGE.resize((32, 32)))  # Resize to model input size
        img_array = img_array / 255.0  # Normalize if needed
        input_data = np.expand_dims(img_array, axis=0)  # Add batch dimension
        pred = model.predict(input_data)
        class_idx = np.argmax(pred)
        # print(f"class_idx: {class_idx}")
        class_name = class_names[class_idx]
        print(f"Class name: {class_name}")
        label_text.config(text=f"Predicted: {class_name}")
    else:
        label_text.config(text="Model or image not loaded.")

# Список назв класів зображень (назв об'єктів)
class_names = [
    'літак', 'автомобіль', 'птах', 'кіт', 'олень', 'собака', 'жаба', 'кінь', 'корабель', 'вантажівка'
]
MODEL_PATH = 'model.h5'

# Перевірка
# print(MODEL_PATH)
# print(class_names)



# === INTERFACE ===
root = TkinterDnD.Tk()
root.title("Drag and Drop Image")
root.geometry("400x500")
# === CONTROLS ===
drop_area = Label(root, text="Drop your images here", bg="lightgray", width=40, height=10)
drop_area.pack(pady=20)

# Register the drop target
drop_area.drop_target_register(DND_FILES)
drop_area.dnd_bind('<<Drop>>', handle_drop)

# Label to display the image
label = Label(root, wraplength=50)
label.pack(pady=10, padx=10)

# Result label
label_text = Label(root, text="Result of our model")
label_text.pack(pady=10)

# Predict button
predict_button = Button(root, text="Predict", command=predict_image)
predict_button.pack(pady=10)


if not os.path.exists(MODEL_PATH):
    # LEARNING
    # import learning
    #Just to avoid error during run
    print("MODEL NOT READY YET")

else: # Якщо модель вже існує
    print("MODEL READY")
    model = load_model(MODEL_PATH)
    print(FILE_PATH)

    # FROM THE LESSON
    # # Для візуалізації
    # import matplotlib.pyplot as plt
    # model = load_model(MODEL_PATH)
    # # Перевірка моделі на 1 прикладі
    # import numpy as np
    # X_test = np.load('X_test.npy')
    # index = 42
    # img = X_test[index]
    # plt.imshow(img) # Показуємо наше зображення
    # plt.axis('off')
    # plt.show()
    # # Передбачення (Логіка передбачення)
    # pred = model.predict(img.reshape(1, 32, 32, 3))
    # name = class_names[np.argmax(pred)] # Назва об'єкта з максимальною вірогідністю
    # print(f"Name: {name}")

root.mainloop()

