# 🌸 Flower Classification using VGG16

A deep learning project that classifies flower images into 5 categories using Transfer Learning with VGG16 architecture.

## 📁 Project Structure
```flower_classification/
├── predict_flower.py # Main prediction script
├── requirements.txt # Python dependencies
├── README.md # Project documentation
├── models/ # Trained model (92.98 MB)
│ └── flower_classification_model.keras
├── samples/ # Sample test images
│ ├── sunflower.jpg # Sunflower sample
│ └── rose.jpg # Rose sample
└── src/ # Source code
└── train.py # Training code from Google Colab
```


## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- TensorFlow 2.x

### Installation
```bash
git clone https://github.com/infantjesy-wq/flower_classification.git
cd flower_classification
pip install -r requirements.txt
```
### Usage
```bash
python predict_flower.py
# When prompted, enter: samples/sunflower.jpg
```

## 🔧 Model Details
- **Base Model**: VGG16 (pre-trained on ImageNet)
- **Input Size**: 224 × 224 pixels
- **Output Classes**: daisy, dandelion, roses, sunflowers, tulips
- **Training**: Google Colab with GPU

## 🌼 Sample Images
Test with provided images:
- `samples/sunflower.jpg`
- `samples/rose.jpg`

## 🎯 Example Output

Enter image path: samples/sunflower.jpg
Predicted Class: sunflowers
Confidence: 94.23%
## ⚠️ Note
Model file is 92.98 MB (larger than GitHub's recommended 50 MB).

## 👨‍💻 Author
C. Infant Jesy

## 📄 License
MIT License
