
# 🩺 LatentPolyp – AI-Powered Colonic Polyp Detection & Classification

### Variational Representation Learning for Accurate Polyp Detection and Intelligent Clinical Decision Support

<p align="center">
  <strong>An AI-powered healthcare system combining Deep Learning, β-Variational Autoencoders, and Transformer-based NLP to assist in early colorectal cancer screening.</strong>
</p>

---

## 📌 Overview

**LatentPolyp** is an intelligent, AI-powered medical assistance system designed to detect and classify colonic polyps from colonoscopy images using advanced deep learning techniques.

The system utilizes a **β-Variational Autoencoder (β-VAE)** to extract meaningful and compact latent representations from medical images. These representations are passed to a classification network to identify different polyp categories and gastrointestinal conditions.

In addition to image-based analysis, LatentPolyp integrates a **T5 Transformer-based Natural Language Processing (NLP) module** that analyzes patient medical history and clinical notes to generate personalized clinical suggestions, risk assessments, and follow-up recommendations.

The project aims to support gastroenterologists by combining medical image analysis with intelligent clinical decision support in a single web-based application.

## 🎯 Key Objectives

- Automate colonic polyp detection and classification using deep learning.
- Learn robust and meaningful image representations using β-VAE.
- Perform multi-class classification using extracted latent features.
- Integrate patient medical history into the diagnostic workflow.
- Generate intelligent clinical suggestions using the T5 Transformer.
- Provide a secure web interface for patient management and diagnostic reports.

## ✨ Key Features

- **AI-Based Image Analysis:** Processes colonoscopy images for automated polyp classification.
- **β-VAE Feature Extraction:** Learns compact 256-dimensional latent representations.
- **Multi-Class Classification:** Identifies adenomas, hyperplastic polyps, and other gastrointestinal conditions.
- **Patient Management:** Maintains patient details and medical history.
- **Clinical Decision Support:** Uses T5 to generate contextual clinical suggestions.
- **Risk Assessment:** Provides AI-generated risk-related insights.
- **Report Generation:** Displays classification results, confidence scores, and clinical recommendations.
- **Doctor Authentication:** Provides secure login and access to patient records.
- **Web-Based Interface:** Enables doctors to interact with the system through a browser.

## 🧠 System Architecture

LatentPolyp follows a modular architecture that combines computer vision, deep learning, NLP, and database management.

### Workflow

```text
       Colonoscopy Image
               |
               v
       Image Preprocessing
     (Resize / Normalize)
               |
               v
        β-VAE Encoder
               |
               v
        Latent Space
      (256 Dimensions)
               |
               v
      Latent Classifier
               |
               v
      Polyp Classification
               |
               |
               v
      T5 Transformer Model <---- Patient Medical History
               |
               v
     Clinical Suggestions
    (Risk / Treatment / Follow-up)
               |
               v
        MySQL Database
               |
               v
        Flask Web Interface
               |
               v
       Diagnostic Report
```

### Core AI Components

**1. β-Variational Autoencoder (β-VAE)**

The β-VAE model learns compact and disentangled representations from colonoscopy images.

- Image encoding and feature extraction.
- 256-dimensional latent feature representation.
- Captures structural, morphological, and visual patterns.
- Supports robust downstream classification.

**2. Latent Space Classification**

The extracted latent vectors are processed by a deep neural network classifier to identify different gastrointestinal categories.

**3. T5 Transformer-Based Clinical Suggestions**

The T5 model processes patient medical history and clinical notes to generate contextual suggestions, including:

- Clinical recommendations.
- Risk assessment.
- Follow-up schedules.
- Patient-specific insights.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| AI Architecture | β-Variational Autoencoder |
| Classification | Deep Neural Network |
| NLP | T5 Transformer |
| NLP Framework | Hugging Face Transformers |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Database | MySQL |
| Image Processing | Pillow, NumPy |
| Data Processing | Pandas, Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Development Environment | Anaconda / Jupyter Notebook |

## ⚙️ System Requirements

### Software Requirements

- Python 3.8 – 3.10
- PyTorch 2.0+
- Flask 2.3.0+
- MySQL Server 8.0+
- Transformers 4.30.0+
- NumPy
- Pandas
- Scikit-learn
- Pillow
- Matplotlib
- Seaborn

### Hardware Requirements

- Processor: Intel Core i5 (8th Gen) or AMD Ryzen 5
- RAM: Minimum 8 GB
- Storage: 256 GB SSD recommended
- GPU: NVIDIA GPU optional but recommended
- Operating System: Windows 10 (64-bit) or Ubuntu 20.04 LTS

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/LatentPolyp.git
```

```bash
cd LatentPolyp
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install torch torchvision
pip install flask
pip install transformers
pip install numpy pandas scikit-learn
pip install pillow matplotlib seaborn
pip install mysql-connector-python
```

### 4. Configure MySQL Database

1. Install and start MySQL Server.
2. Create the project database.
3. Configure database credentials in the application.
4. Ensure the required patient, doctor, and diagnostic result tables are available.

Example:

```sql
CREATE DATABASE latentpolyp;
```

### 5. Configure AI Models

Ensure the trained β-VAE model, classification model, and required T5 model resources are available in their respective project directories.

Update model paths and configuration settings according to your local setup.

### 6. Run the Application

Run the Flask application using the appropriate entry-point file in the repository.

For example, if the entry point is `app.py`:

```bash
python app.py
```

Open the local URL displayed in the terminal to access the application.

> Note: The exact entry-point filename, database configuration, and model paths depend on the repository's actual implementation.

## 📂 Project Modules

| Module | Description |
|---|---|
| User Authentication | Doctor login and access management |
| Patient Management | Add, update, and manage patient records |
| Image Upload | Upload and validate colonoscopy images |
| Image Preprocessing | Resize, normalize, and augment images |
| β-VAE Model | Learn latent image representations |
| Latent Classifier | Predict polyp categories |
| T5 Suggestion Module | Generate clinical suggestions |
| Database Management | Store patient information and diagnostic results |
| Report Generation | Display and generate diagnostic reports |

## 🔬 Expected System Output

The system is designed to provide:

- Predicted polyp category.
- Classification confidence score.
- AI-generated clinical suggestions.
- Risk-related insights.
- Recommended follow-up information.
- Patient diagnostic history and reports.

## 🔮 Future Enhancements

- Real-time polyp detection from colonoscopy video streams.
- Improved classification using larger and more diverse datasets.
- Cloud-based deployment for healthcare institutions.
- Mobile application integration.
- Explainable AI for improved model interpretability.
- Multilingual clinical report generation.
- Integration with hospital information management systems.

## 👨‍💻 Project Contributors

**Developed as a Major Project – B.Tech Computer Science and Engineering (2022–2026)**

| Name | Registration Number |
|---|---|
| Pavan Kumar Reddy Munnam | 22F01A05C6 |
| Papadesu Gayatri | 22F01A05C2 |
| Pallekonda Prem Kumar | 22F01A05C1 |

**Project Guide:** K. Kiran Kumar

**Institution:** St. Ann's College of Engineering and Technology, Chirala.

## ⚠️ Disclaimer

LatentPolyp is an academic AI-assisted research and decision-support project. Its predictions and generated clinical suggestions are intended for research and educational purposes only. They are not a substitute for professional medical diagnosis, clinical judgment, or treatment decisions.

## 📜 License

This project is developed for academic and educational purposes.
