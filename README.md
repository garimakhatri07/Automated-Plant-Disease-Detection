# 🌿 Automated Plant Disease Detection Using Deep Learning

**Project Status:** Ongoing Internship Project  
**Internship Organization:** Labmentix

## 📌 Project Overview

This project is being developed as part of my ongoing **Data Science Internship at Labmentix**.

Automated Plant Disease Detection is a deep learning-based application that identifies potential plant diseases from leaf images.

The project uses **ResNet50 Transfer Learning** with fine-tuning to classify plant leaf images into 15 disease and healthy categories. An interactive Streamlit application allows users to upload leaf images, view predictions, explore confidence scores, and visualize model decision-making regions using Grad-CAM.

## 🎯 Project Objectives

- Detect plant diseases from leaf images using deep learning.
- Implement CNN and ResNet50 transfer learning.
- Improve classification performance through fine-tuning.
- Evaluate model performance using classification metrics.
- Visualize model predictions using Grad-CAM.
- Develop an interactive Streamlit application.

## 📂 Dataset Information

The project uses a **15-class subset of the PlantVillage dataset**.

| Dataset Detail | Information |
|---|---:|
| Total Images | 20,638 |
| Total Classes | 15 |
| Training Split | 70% |
| Validation Split | 15% |
| Testing Split | 15% |
| Image Size | 224 × 224 |

The dataset includes healthy and diseased leaf images from pepper, potato, and tomato plants.

## 🧠 Deep Learning Models

Two model approaches were implemented:

1. **Baseline CNN:** A custom Convolutional Neural Network developed for plant disease classification.
2. **ResNet50 Transfer Learning:** A pretrained ResNet50 model followed by fine-tuning to improve classification performance.

### Final Model Performance

| Metric | Result |
|---|---:|
| Model | Fine-Tuned ResNet50 |
| Test Accuracy | 97.67% |
| Test Images | 3,096 |
| Number of Classes | 15 |

The reported accuracy is based on the held-out test set and does not guarantee equivalent performance on real-world field images.

## 🔍 Application Features

- Upload plant leaf images in JPG, JPEG, and PNG formats.
- Predict the plant disease or healthy class.
- Display prediction confidence.
- Show the top three predicted classes.
- Generate Grad-CAM heatmaps.
- Display disease descriptions and recommendations.
- Interactive dashboard with project information and model performance.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Model Architecture | CNN, ResNet50 |
| Image Processing | OpenCV, Pillow |
| Data Analysis | NumPy, Pandas |
| Visualization | Matplotlib |
| Explainable AI | Grad-CAM |
| Web Application | Streamlit |
| Version Control | Git, Git LFS |

## 📁 Project Structure

```text
Automated_Plant_Disease_Detection/
│
├── app.py
├── requirements.txt
├── README.md
├── class_names.json
├── final_plant_disease_resnet50.keras
├── .gitattributes
├── .gitignore
│
└── Plant_Disease_Detection.ipynb
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Automated-Plant-Disease-Detection
```

### 2. Create and Activate Environment

```bash
conda create -n plantdisease python=3.12
conda activate plantdisease
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the Model Through Git LFS

```bash
git lfs install
git lfs pull
```

### 5. Run the Streamlit Application

```bash
streamlit run app.py
```

## 📊 Model Explainability – Grad-CAM

Grad-CAM (Gradient-weighted Class Activation Mapping) is used to visualize image regions that contribute to the model's prediction.

It provides a visual explanation of the model's output but does not represent precise disease-boundary detection.

## ⚠️ Limitations

- The model was trained on a 15-class subset of PlantVillage.
- Performance on controlled dataset images may differ from real-world field conditions.
- Image quality, lighting, backgrounds, and plant varieties may affect predictions.
- Predictions should be verified by agricultural experts before making crop-management decisions.

## 🚀 Future Improvements

- Expand the dataset with real-world field images.
- Improve model generalization across different environmental conditions.
- Add more plant species and disease categories.
- Complete cloud deployment.
- Explore additional model architectures and performance optimization.
 
## 🚀 Live Demo

**[Click here to access the deployed application](https://automated-plant-disease-detection-dgrehmduehwsqlszyq45fg.streamlit.app/)**

## 👩‍💻 Author

**Garima N. Khatri**

GitHub: https://github.com/garimakhatri07

## 🏢 Internship Context

Developed as part of my ongoing **Data Science Internship at Labmentix**.

---

*An ongoing internship project focused on applying deep learning to agricultural disease detection.*
