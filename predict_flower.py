import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from PIL import Image
import os

# Load model
model = load_model('models/flower_classification_model.keras')

# SAME order as training
class_names = ['dandelion', 'daisy', 'roses', 'sunflowers', 'tulips']

# ENTER IMAGE PATH HERE
img_path = input("Enter image path: ")

# 🔍 CHECK FILE EXISTS
assert os.path.exists(img_path), "❌ Image path is wrong!"

# Load image safely
img = Image.open(img_path).convert('RGB')

# Show ORIGINAL image (proof)
plt.imshow(img)
plt.axis('off')
plt.title("INPUT IMAGE")
plt.show()

# Preprocess
img_resized = img.resize((224,224))
img_array = np.array(img_resized) / 255.0
img_input = np.expand_dims(img_array, axis=0)

# Predict
pred = model.predict(img_input)
predicted_index = np.argmax(pred)
predicted_label = class_names[predicted_index]
confidence = np.max(pred) * 100

print("Predicted Class:", predicted_label)
print("Confidence:", f"{confidence:.2f}%")
