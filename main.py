import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf
from keras.src.utils import img_to_array

# Load the trained CNN model
model = tf.keras.models.load_model("C://Users//HP//Desktop//salma//hamza//model.h5")

# Define your class names
# class_names = ["freshapple", "freshbanana",  "freshorange", "rottenapple", "rottenbanana", "rottenorange" ]
# Define class labels
class_names = ['freshapple', 'freshbanana', 'freshorange', 'rottenapple', 'rottenbanana', 'rottenorange']
# Initialize variables
uploaded_image = None
img_display = None


def switch_to_second_page():
    """Switch the interface to the second page after an image is uploaded."""
    first_page.pack_forget()
    second_page.pack(fill="both", expand=True)


def switch_to_first_page():
    """Switch the interface back to the first page."""
    second_page.pack_forget()
    first_page.pack(fill="both", expand=True)
    result_label.config(text="")
    image_box.config(image="")  # Clear the image box


def upload_image():
    """Handle image upload and switch to the second page."""
    global uploaded_image, img_display
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg;*.jpeg;*.png")])
    if not file_path:
        return
    # Load and resize the image to match the model input size
    uploaded_image = Image.open(file_path).resize((224, 224))  # Resize to match model input
    img_display = ImageTk.PhotoImage(uploaded_image)
    image_box.config(image=img_display)
    image_box.image = img_display
    result_label.config(text="")  # Clear previous result
    switch_to_second_page()


def check_result():
    """Run the CNN model on the uploaded image and display the prediction."""
    if not uploaded_image:
        messagebox.showerror("Error", "Please upload an image first!")
        return

    # Preprocess the image for prediction
    img_array = np.array(uploaded_image)  # Convert to a NumPy array
    img_array = img_array / 255.0  # Normalize pixel values to [0, 1]
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension (1, 150, 150, 3)

    # Make prediction
    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions, axis=1)[0]
    confidence = np.max(predictions) * 100

    # Show the result
    fruit_name = class_names[predicted_class] if predicted_class < len(class_names) else "Unknown"
    condition = "Fresh" if fruit_name not in ("rottenapple", "rottenbanana", "rottenorange") else "Rotten"# Adjust this logic based on your model
    result_label.config(
        text=f"Fruit Name: {fruit_name}   Condition: {condition}   Accuracy: {confidence:.2f}%",
        fg="green" if condition == "Fresh" else "red"
    )


# Create the GUI
root = tk.Tk()
root.title("Fruit Health Detector")
root.geometry("800x600")

# First Page
first_page = tk.Frame(root)

title_label = tk.Label(first_page, text="Fruit Health Detector", font=("Arial", 24))
title_label.pack(pady=50)

upload_button = tk.Button(first_page, text="Upload Image", command=upload_image, bg="blue", fg="white", font=("Arial", 14))
upload_button.pack(pady=20)

first_page.pack(fill="both", expand=True)

# Second Page
second_page = tk.Frame(root)

title_label2 = tk.Label(second_page, text="Fruit Health Detector", font=("Arial", 24))
title_label2.pack(pady=10)

image_box = tk.Label(second_page, text="Image Box", borderwidth=2, relief="solid", width=300, height=200)
image_box.pack(pady=10)

result_label = tk.Label(second_page, text="", font=("Arial", 14))
result_label.pack(pady=10)

button_frame = tk.Frame(second_page)
button_frame.pack()

check_button = tk.Button(button_frame, text="Check Result", command=check_result, bg="blue", fg="white", font=("Arial", 12))
check_button.grid(row=0, column=0, padx=20)

back_button = tk.Button(button_frame, text="Back", command=switch_to_first_page, bg="gray", fg="white", font=("Arial", 12))
back_button.grid(row=0, column=1, padx=20)

# Run the GUI
root.mainloop()


def preprocess_image(image):
    target_size = (100, 100)
    image = cv2.resize(image, target_size)
    image = image / 255.0
    return img_to_array(image)
