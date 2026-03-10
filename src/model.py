import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, regularizers
from PIL import Image
import mlflow
import mlflow.tensorflow
import matplotlib.cm as cm

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


class FashionCNN:
    def __init__(self, model_path="fashion_cnn_resnet.keras"):
        self.model_path = model_path
        self.class_names = ['Camiseta/Top', 'Calça', 'Suéter', 'Vestido', 'Casaco',
                            'Sandália', 'Camisa', 'Tênis', 'Bolsa', 'Bota']
        self.model = None

    def residual_block(self, x, filters, stride=1, name=None):
        shortcut = x
        x = layers.Conv2D(filters, 3, strides=stride, padding='same',
                          kernel_regularizer=regularizers.l2(1e-4), name=f"{name}_conv1" if name else None)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Conv2D(filters, 3, strides=1, padding='same',
                          kernel_regularizer=regularizers.l2(1e-4), name=f"{name}_conv2" if name else None)(x)
        x = layers.BatchNormalization()(x)

        if stride != 1 or shortcut.shape[-1] != filters:
            shortcut = layers.Conv2D(filters, 1, strides=stride, padding='same')(shortcut)
            shortcut = layers.BatchNormalization()(shortcut)

        x = layers.Add()([shortcut, x])
        x = layers.Activation('relu')(x)
        return x

    def build_model(self):
        inputs = layers.Input(shape=(28, 28, 1))
        data_augmentation = tf.keras.Sequential([
            layers.RandomTranslation(0.1, 0.1),
            layers.RandomZoom(0.1),
            layers.RandomFlip("horizontal"),
        ])
        x = data_augmentation(inputs)
        x = layers.Conv2D(32, 3, padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)

        x = self.residual_block(x, 32, name="res1")
        x = self.residual_block(x, 64, stride=2, name="res2")
        x = layers.Dropout(0.3)(x)
        x = self.residual_block(x, 128, stride=2, name="res3")  # Camada alvo para Grad-CAM

        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        outputs = layers.Dense(10, activation='softmax')(x)

        self.model = models.Model(inputs, outputs)
        self.model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    def train(self, epochs: int, batch_size: int):
        mlflow.set_experiment("Fashion_UFV_ResNet")
        (X_train, y_train), (X_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
        X_train = X_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
        X_test = X_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

        if self.model is None: self.build_model()

        with mlflow.start_run():
            mlflow.tensorflow.autolog()
            history = self.model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size,
                                     validation_data=(X_test, y_test))
            self.model.save(self.model_path)
        return history

    def load(self) -> bool:
        if os.path.exists(self.model_path):
            self.model = tf.keras.models.load_model(self.model_path)
            return True
        return False

    def generate_gradcam(self, preprocessed_img, last_conv_layer_name="res3_conv2"):
        grad_model = models.Model([self.model.inputs],
                                  [self.model.get_layer(last_conv_layer_name).output, self.model.output])
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(preprocessed_img)
            loss = predictions[:, np.argmax(predictions[0])]

        grads = tape.gradient(loss, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., np.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)

        heatmap = cv2.resize(heatmap.numpy(), (28, 28))
        jet = cm.get_cmap("jet")
        jet_colors = jet(heatmap)[:, :, :3]

        img_back = np.squeeze(preprocessed_img)
        img_back = np.stack((img_back,) * 3, axis=-1)
        superimposed = jet_colors * 0.4 + img_back * 0.6
        return (superimposed * 255).astype(np.uint8)

    def predict_single(self, img_array):
        if img_array is None: return None, None
        if len(img_array.shape) == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_array.copy()

        res = cv2.resize(gray, (28, 28)).astype('float32') / 255.0
        arr = res.reshape(1, 28, 28, 1)
        preds = self.model.predict(arr, verbose=0)[0]
        return {self.class_names[i]: float(preds[i]) for i in range(10)}, arr

    def predict_batch(self, files):
        if not files: return "Nenhum arquivo enviado."
        resultados = []
        for f in files:
            path = f.name if hasattr(f, 'name') else f
            img = np.array(Image.open(path))
            labels, _ = self.predict_single(img)
            top = max(labels, key=labels.get)
            resultados.append(f"✅ {os.path.basename(path)}: {top} ({labels[top] * 100:.1f}%)")
        return "\n".join(resultados)