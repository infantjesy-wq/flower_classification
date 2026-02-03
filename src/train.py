"""
EXACT TRAINING CODE FROM GOOGLE COLAB

Note: This code contains Colab-specific commands (!wget, !ls, etc.)
      and is meant to be run in Google Colab, not locally.

For local training, download the dataset manually and remove the ! commands.
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping

from tensorflow import keras

from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.models import Model
!ls
!wget -O animals.zip https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz
!tar -xvf animals.zip
import os
file_names = os.listdir('flower_photos')
print(file_names)
import os

dataset_path = '/content/flower_photos'
total_images = 0

for folder in os.listdir(dataset_path):
    folder_path = os.path.join(dataset_path, folder)
    if os.path.isdir(folder_path):
        total_images += len(os.listdir(folder_path))

print("Total images:", total_images)
#Display Sample Images
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

img = mpimg.imread('/content/flower_photos/roses/10090824183_d02c613f10_m.jpg')
plt.imshow(img)
plt.axis('off')
from PIL import Image
import os

dataset_path = '/content/flower_photos'
resized_path = '/content/flower_resized'

os.makedirs(resized_path, exist_ok=True)

for folder in os.listdir(dataset_path):

    folder_path = os.path.join(dataset_path, folder)

    if not os.path.isdir(folder_path):
        continue

    save_path = os.path.join(resized_path, folder)
    os.makedirs(save_path, exist_ok=True)

    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)

        img = Image.open(img_path)
        img = img.resize((224,224))
        img = img.convert('RGB')

        img.save(os.path.join(save_path, img_name))
import os

dataset_path = '/content/flower_resized'

class_names = os.listdir(dataset_path)
print("Classes:", class_names)
label_dict = {}

for i, name in enumerate(class_names):
    label_dict[name] = i

print("Label Dictionary:", label_dict)
import cv2

X = []
Y = []

dataset_path = '/content/flower_resized'
class_names = []

for folder in os.listdir(dataset_path):
    folder_path = os.path.join(dataset_path, folder)
    if os.path.isdir(folder_path):
        class_names.append(folder)

print("Classes:", class_names)

for label, folder in enumerate(class_names):
    folder_path = os.path.join(dataset_path, folder)

    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)

        img = cv2.imread(img_path)

        if img is not None:
            img = cv2.resize(img, (224, 224))  # 🔥 FIX
            X.append(img)
            Y.append(label)

X = np.array(X)
Y = np.array(Y)

print("X shape:", X.shape)
print("Y shape:", Y.shape)
print("Unique labels:", np.unique(Y))
class_names = ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips']
class_to_label = {
    'daisy': 0,
    'dandelion': 1,
    'roses': 2,
    'sunflowers': 3,
    'tulips': 4
}
labels = []

for folder in class_names:
    folder_path = os.path.join(dataset_path, folder)
    for img_name in os.listdir(folder_path):
        labels.append(class_to_label[folder])

Y = np.array(labels)
print(np.unique(Y))
#train test split
from sklearn.model_selection import train_test_split

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=2
)

print(X_train.shape, X_test.shape)
#scaling
X_train_scaled = X_train / 255.0
X_test_scaled  = X_test / 255.0
#load vgg16
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import VGG16
vgg_model = VGG16(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)
#freeze vgg layer
for layer in vgg_model.layers:
    layer.trainable = False
#build model
model = keras.Sequential([
    vgg_model,
    keras.layers.Flatten(),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dense(5, activation='softmax')
])

#compile model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

datagen.fit(X_train_scaled)


from tensorflow.keras.callbacks import EarlyStopping
early_stop = EarlyStopping(
    monitor='val_accuracy',
    patience=3,
    restore_best_weights=True
)

#train model
history = model.fit(
    datagen.flow(X_train_scaled, Y_train, batch_size=32),
    validation_data=(X_test_scaled, Y_test),
    epochs=20,
    callbacks=[early_stop]
)


#evaluate model
loss, acc = model.evaluate(X_test_scaled, Y_test)
print("Test Accuracy:", acc)
#save model
model.save('flower_classification_model.keras')
from tensorflow.keras.models import load_model

model = load_model('flower_classification_model.keras')
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from PIL import Image
import os

# Load model
model = load_model('flower_classification_model.keras')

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
