# 🩺 Kidney Stone Detection System

A web-based medical imaging application that uses **Hybrid CNN + SVM** deep learning models to detect kidney abnormalities from CT scan images.

## 🚀 Overview
This project provides an automated diagnostic tool for detecting four types of kidney conditions:
- **Normal**: Healthy kidney scan.
- **Cyst**: Fluid-filled sacs in the kidney.
- **Tumor**: Abnormal cell growth or masses.
- **Stone**: Solid masses formed from crystals (kidney stones).

The system utilizes a **DenseNet** feature extractor combined with a **Support Vector Machine (SVM)** classifier to provide high-accuracy predictions.

## ✨ Features
- **Real-time Image Analysis**: Upload CT scans and get instant results.
- **Hybrid Model Architecture**: Combines the powerful feature extraction of CNNs with the robust classification of SVM.
- **Streamlit Interface**: A clean, modern, and user-friendly web interface.
- **Automated Preprocessing**: Handles image resizing, normalization, and formatting automatically.

## 🛠️ Technology Stack
- **Frontend**: [Streamlit](https://streamlit.io/)
- **Deep Learning**: [TensorFlow](https://www.tensorflow.org/) / [Keras](https://keras.io/)
- **Machine Learning**: [Scikit-learn](https://scikit-learn.org/)
- **Image Processing**: [Pillow](https://python-pillow.org/) (PIL)
- **Data Manipulation**: [NumPy](https://numpy.org/)
- **Model Serialization**: [Joblib](https://joblib.readthedocs.io/)

## 📂 Project Structure
```text
kidney_stone/
├── app.py                      # Main Streamlit application
├── model_converter.py          # Utility script for model compatibility
├── requirements.txt            # Project dependencies
├── kidney_stone_full_pipeline.pkl # Main model file
├── kidney_stone_hybrid_model.pkl  # Alternative model file
├── CT-KIDNEY-DATASET-...       # Dataset directory (Normal, Cyst, Tumor, Stone)
└── kidney_env/                 # Python virtual environment
```

## ⚙️ Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd kidney_stone
   ```

2. **Set up the environment**:
   It is recommended to use the provided virtual environment:
   ```bash
   .\kidney_env\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🏃 How to Run

Launch the Streamlit application with the following command:
```bash
streamlit run app.py
```

The app will be available at `http://localhost:8501`.

## 📊 Dataset
The model is trained on the **CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone**, which contains thousands of labeled CT scan images for each category.

## 📝 Disclaimer
This application is for **educational and research purposes only**. It should not be used as a substitute for professional medical diagnosis. Always consult with a qualified healthcare provider for medical advice.

---
Developed for Kidney Stone Detection using Hybrid CNN + SVM.
