# 👔 Fashion AI Classifier: High-Performance ResNet & MLOps Pipeline

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg?style=for-the-badge&logo=python)](https://www.python.org/)
[![TensorFlow 2.15](https://img.shields.io/badge/TensorFlow-2.15-FF6F00.svg?style=for-the-badge&logo=tensorflow)](https://tensorflow.org/)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-012939.svg?style=for-the-badge&logo=mlflow)](https://mlflow.org/)
[![ONNX](https://img.shields.io/badge/ONNX-Standard-005CED.svg?style=for-the-badge&logo=onnx)](https://onnx.ai/)

Este projeto implementa uma solução de **Deep Learning de nível produção** para classificação de vestuário. Desenvolvido como projeto de especialização em **IA pela UFV**, ele demonstra o ciclo completo de vida de um modelo (ML Lifecycle), integrando arquitetura de rede residual, governança com MLOps, explicabilidade e interoperabilidade.

---

## 🏗️ Decisões de Arquitetura e Engenharia

### 1. Por que ResNet? (Deep Residual Learning)
Diferente das CNNs tradicionais, esta implementação utiliza **Residual Blocks**. Como Gestor e Desenvolvedor, optei por esta arquitetura para mitigar o problema do *Vanishing Gradient*.
* **Skip Connections:** Permitem o fluxo do gradiente por camadas de atalho, garantindo que o desempenho não degrade com o aumento da profundidade.
* **Global Average Pooling (GAP):** Substituímos camadas `Flatten` densas por GAP para reduzir o número de parâmetros em **~60%**, combatendo o overfitting e otimizando o footprint de memória.



### 2. Pipeline de Explicabilidade (XAI)
Implementei o **Grad-CAM** (Gradient-weighted Class Activation Mapping). Em um contexto de negócios, a explicabilidade é crucial para auditar decisões da IA. O sistema gera heatmaps que visualizam os campos receptivos de maior ativação na última camada convolucional.



---

## 🚀 Governança com MLOps (MLflow)

O projeto integra o **MLflow** para gerenciamento de experimentos, transformando o desenvolvimento em um processo científico e auditável.

* **Reproduzibilidade:** Registro automático de versões de bibliotecas, sementes aleatórias e hiperparâmetros.
* **Tracking de Métricas:** Monitoramento de `val_loss` e `val_accuracy` em tempo real.
* **Artifact Store:** Armazenamento centralizado de modelos treinados e logs de execução.

**Para visualizar o dashboard de experimentos:**
```bash
mlflow ui
```

## 🛠️ Stack Tecnológica & Interoperabilidade
* **Core**: TensorFlow 2.15 + Keras.

* **Deployment Ready**: Exportação para **ONNX Runtime**, permitindo execução otimizada em ambientes C++, C# e Mobile.

* **Interface**: UI reativa com Gradio, suportando análise individual e processamento em lote via OpenCV.

* **Configuração**: Arquitetura 12-Factor App utilizando .env para desacoplamento de parâmetros de infraestrutura.

---

| **Categoria**            | **F1-Score** | **Recal** | **Precisão** |
|--------------------------|--------------|-----------|--------------|
| **Geral (Weighted Avg)** | **0.91**     | **0.91**  | **0.92**     |

#### Nota de Engenharia: O modelo apresentou resiliência em classes desafiadoras como Camiseta vs Camisa, resultado de uma estratégia robusta de Data Augmentation integrada diretamente no grafo computacional.

---
## 📂 Estrutura Modular
````
├── app.py               # Servidor Gradio & Ponto de entrada da UI
├── analytics.py         # Engine de geração de evidências técnicas
├── export_onnx.py       # Conversor de interoperabilidade (Keras -> ONNX)
├── src/
│   ├── model.py         # Classe FashionCNN, ResNet & Lógica Grad-CAM
│   └── utils.py         # Helpers de I/O e geradores de massa de teste
├── docs/                # Artefatos de performance (Confusion Matrix, Reports)
└── mlruns/              # Banco de dados de experimentos MLflow
````

## ⚙️ Instalação
1. Clone o repositório e crie um ambiente virtual.

2. Instale as dependências:
````
pip install -r requirements.txt
````

3. Inicie a aplicação:
````
python app.py
````