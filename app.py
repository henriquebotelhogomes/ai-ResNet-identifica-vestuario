import os
import gradio as gr
from dotenv import load_dotenv
from src.model import FashionCNN
from src.utils import generate_test_images
from analytics import plot_history, plot_cm
import tensorflow as tf

load_dotenv()
MODEL_PATH = os.getenv("MODEL_PATH", "fashion_cnn_resnet.keras")
SERVER_NAME = os.getenv("SERVER_NAME", "127.0.0.1")
SERVER_PORT = int(os.getenv("SERVER_PORT", "7860"))


def main():
    if not os.path.exists("docs"): os.makedirs("docs")
    generate_test_images()
    ai = FashionCNN(model_path=MODEL_PATH)

    if not ai.load():
        history = ai.train(epochs=int(os.getenv("EPOCHS", "30")), batch_size=64)
        plot_history(history)

    # Update Analytics
    (_, _), (X_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    X_test = X_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    plot_cm(ai.model, X_test, y_test, ai.class_names)

    def predict_and_explain(img):
        labels, proc_arr = ai.predict_single(img)
        heatmap = ai.generate_gradcam(proc_arr)
        return labels, heatmap

    with gr.Blocks(theme=gr.themes.Monochrome()) as demo:
        gr.Markdown("# 👔 Fashion AI ResNet + Grad-CAM (UFV)")
        with gr.Tab("🖼️ Análise Individual"):
            with gr.Row():
                input_img = gr.Image(type="numpy", label="Input")
                btn = gr.Button("Analisar", variant="primary")
            with gr.Row():
                out_lbl = gr.Label(num_top_classes=3)
                out_heat = gr.Image(label="Grad-CAM Visualization")
            btn.click(predict_and_explain, inputs=input_img, outputs=[out_lbl, out_heat])

        with gr.Tab("📂 Lote"):
            file_in = gr.File(file_count="multiple")
            btn_b = gr.Button("Processar")
            out_txt = gr.Textbox(lines=10)
            btn_b.click(ai.predict_batch, inputs=file_in, outputs=out_txt)

    demo.launch(server_name=SERVER_NAME, server_port=SERVER_PORT, debug=True)


if __name__ == "__main__": main()