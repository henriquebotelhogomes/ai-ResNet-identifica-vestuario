import tensorflow as tf
import tf2onnx
import onnx
import os

model = tf.keras.models.load_model("fashion_cnn_resnet.keras")
spec = (tf.TensorSpec((None, 28, 28, 1), tf.float32, name="input"),)
model_proto, _ = tf2onnx.convert.from_keras(model, input_signature=spec, opset=13)

with open("fashion_model.onnx", "wb") as f:
    f.write(model_proto.SerializeToString())
print("✅ Exportado para fashion_model.onnx")