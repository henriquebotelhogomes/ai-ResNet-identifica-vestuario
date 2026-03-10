import tensorflow as tf
import numpy as np
import cv2
import sys

def predict_clothing(image_path):
    # 1. Carregar modelo
    model = tf.keras.models.load_model('fashion_cnn_model.keras')
    class_names = ['Camiseta', 'Calça', 'Pulôver', 'Vestido', 'Casaco', 
                   'Sandália', 'Camisa', 'Tênis', 'Bolsa', 'Bota']

    # 2. Processar a imagem (Exatamente como no treino)
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (28, 28))
    img = img / 255.0
    img = np.reshape(img, (1, 28, 28, 1)) # Batch de 1 imagem

    # 3. Predição
    prediction = model.predict(img)
    result = class_names[np.argmax(prediction)]
    print(f"\n✅ Resultado da Classificação: {result}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        predict_clothing(sys.argv[1])
    else:
        print("Uso: python predict.py ./examples/sua_imagem.jpg")