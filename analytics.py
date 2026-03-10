import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

def plot_history(history):
    if not history: return
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Treino')
    plt.plot(history.history['val_accuracy'], label='Validação')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Treino')
    plt.plot(history.history['val_loss'], label='Validação')
    plt.legend()
    plt.savefig('docs/training_history.png')
    plt.close()

def plot_cm(model, X_test, y_test, class_names):
    preds = model.predict(X_test, verbose=0)
    y_pred = np.argmax(preds, axis=1)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.savefig('docs/confusion_matrix.png')
    plt.close()
    with open('docs/report.txt', 'w') as f:
        f.write(classification_report(y_test, y_pred, target_names=class_names))