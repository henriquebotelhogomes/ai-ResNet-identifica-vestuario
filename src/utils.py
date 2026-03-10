import os
import cv2
import numpy as np
from tensorflow.keras.datasets import fashion_mnist


def generate_test_images(output_dir="test_images", num_images=15):
    if not os.path.exists(output_dir): os.makedirs(output_dir)
    (_, _), (X_test, y_test) = fashion_mnist.load_data()
    class_names = ['Camiseta', 'Calca', 'Sueter', 'Vestido', 'Casaco', 'Sandalia', 'Camisa', 'Tenis', 'Bolsa', 'Bota']

    for i in range(num_images):
        file_path = os.path.join(output_dir, f"{i:03d}_{class_names[y_test[i]]}.png")
        cv2.imwrite(file_path, X_test[i])