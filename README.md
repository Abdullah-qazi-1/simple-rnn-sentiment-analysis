# 🎬 IMDB Movie Review Sentiment Analysis using Simple RNN

An end-to-end Deep Learning project that classifies IMDB movie reviews as **Positive** or **Negative** using a **Simple Recurrent Neural Network (RNN)** built with TensorFlow/Keras, deployed as an interactive **Streamlit** web app.

## 📌 Overview

This project demonstrates the complete workflow of an NLP sentiment analysis pipeline:
- Text preprocessing and word embeddings
- Training a Simple RNN on the IMDB dataset (50,000 labeled reviews)
- Saving and loading the trained model
- Building a simple web interface to test predictions in real time

## 🗂️ Project Structure

```
├── embedding.ipynb          # Word embedding concepts (One-Hot Encoding + Embedding layer)
├── simplernn.ipynb          # Model training on IMDB dataset using Simple RNN
├── prediction.ipynb         # Loading the trained model & testing predictions
├── main.py                  # Streamlit web app for live sentiment prediction
├── simple_rnn_imdb.h5        # Pre-trained Simple RNN model
├── requirements.txt          # Project dependencies
└── README.md
```

## ⚙️ Tech Stack

- **Python**
- **TensorFlow / Keras** – Model building & training (Embedding + SimpleRNN layers)
- **NumPy / Pandas** – Data handling
- **Scikit-learn** – Utilities
- **Streamlit** – Web app deployment
- **Matplotlib / TensorBoard** – Visualization

## 🧠 How It Works

1. **Data**: Uses Keras' built-in IMDB dataset (25,000 training + 25,000 testing reviews), pre-tokenized as integer sequences.
2. **Preprocessing**: Reviews are padded/truncated to a fixed length (`maxlen=500`) using `pad_sequences`.
3. **Model Architecture**:
   - `Embedding` layer to convert word indices into dense vectors
   - `SimpleRNN` layer to capture sequential patterns in text
   - Dense output layer with sigmoid activation for binary classification
4. **Training**: Model is trained with `EarlyStopping` to avoid overfitting.
5. **Inference**: User enters a review in the Streamlit app → text is tokenized & padded → model predicts sentiment with a confidence score.

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit app
```bash
streamlit run main.py
```

The app will open in your browser at `http://localhost:8501`.

## 💻 Usage

1. Enter any movie review in the text box.
2. Click **Classify**.
3. The app will display:
   - **Sentiment**: Positive or Negative
   - **Prediction Score**: Confidence value between 0 and 1

## 📊 Example

**Input:**
> "This movie was fantastic! The acting was great and the plot was thrilling."

**Output:**
> Sentiment: Positive
> Prediction Score: 0.87

## 📁 Notebooks

| Notebook | Purpose |
|---|---|
| `embedding.ipynb` | Learn how word embeddings work (One-Hot → Embedding layer) |
| `simplernn.ipynb` | Full training pipeline of the Simple RNN model on IMDB data |
| `prediction.ipynb` | Load the saved model and run sample predictions |

## 🔮 Future Improvements

- Replace Simple RNN with **LSTM/GRU** for better long-term dependency handling
- Add **Bidirectional RNN** layers for improved accuracy
- Deploy the app on **Streamlit Cloud / Hugging Face Spaces**
- Add support for multi-class sentiment (e.g., very negative → very positive)

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the [issues page](../../issues).

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---
⭐ If you found this project helpful, consider giving it a star!
