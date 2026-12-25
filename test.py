from pathlib import Path
import pickle
import numpy as np
BASE_DIR = Path(__file__).resolve().parent
import tensorflow
from PIL.features import features
from numpy.linalg import norm
from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import GlobalMaxPooling2D, Input
from tensorflow.keras.applications.resnet50 import ResNet50,preprocess_input
from sklearn.neighbors import NearestNeighbors
import cv2
features_list = np.array(pickle.load(open(BASE_DIR/'embeddngs.pkl', 'rb')))
filenames = pickle.load(open(BASE_DIR/'filenames.pkl', 'rb'))
print("Filenames type:", type(filenames))
print("Filenames content:", filenames)

model = ResNet50(weights='imagenet', include_top=False, input_tensor=Input(shape=(224, 224, 3)))
model.trainable = False

model = tensorflow.keras.Sequential([
    model, GlobalMaxPooling2D()
])

img = image.load_img('sample/bag.jpg', target_size=(224, 224))
img_array = image.img_to_array(img)
expanded_img_array = np.expand_dims(img_array, axis=0)
preprocessed_img = preprocess_input(expanded_img_array)
result = model.predict(preprocessed_img).flatten()
normalized_result = (result / norm(result))

neighbors = NearestNeighbors(n_neighbors=6, algorithm = 'brute', metric='euclidean')
neighbors.fit(features_list)

distances, indices = neighbors.kneighbors(normalized_result.reshape(1, -1))

print(indices)

for file in indices[0][1:6]:
    temp_img = cv2.imread(filenames[file])
    cv2.imshow('output', cv2.resize(temp_img, (512,512)))
    cv2.waitKey(0)
