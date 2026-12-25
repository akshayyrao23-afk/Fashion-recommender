
import streamlit as st
import os
from PIL import Image
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

import numpy as np
import pickle
from numpy.linalg import norm
import tensorflow
from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import GlobalMaxPooling2D, Input
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from sklearn.neighbors import NearestNeighbors
from huggingface_hub import hf_hub_download

embeddings_path = hf_hub_download(
    repo_id="theakshayx/fashion-recommender-assets",
    filename="embeddngs.pkl",
    token=False
)

features_list = np.array(pickle.load(open(embeddings_path, 'rb')))
filenames = pickle.load(open(BASE_DIR / 'filenames.pkl', 'rb'))

model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
model.trainable = False
model = tensorflow.keras.Sequential([model, GlobalMaxPooling2D()])

st.title('Fashion Recommender System')


def save_uploaded_file(upload_file):
    try:
        os.makedirs(BASE_DIR / 'uploads', exist_ok=True)
        file_path = BASE_DIR / 'uploads' / upload_file.name

        with open(file_path, 'wb') as f:
            f.write(upload_file.getbuffer())

        return 1

    except Exception as e:
        st.error(f'upload error: {e}')
        return 0


def get_image_path(filename):
    filename = str(filename).replace("\\", "/")
    image_name = Path(filename).name

    possible_paths = [
        Path(filename),
        BASE_DIR / filename,
        BASE_DIR / 'images' / filename,
        BASE_DIR / 'images' / image_name
    ]

    for path in possible_paths:
        if path.is_file():
            return str(path)

    raise FileNotFoundError(
        f"Image not found: {image_name}"
    )


def feature_extraction(img_path, model):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    expanded_img_array = np.expand_dims(img_array, axis=0)
    preprocessed_img = preprocess_input(expanded_img_array)
    result = model.predict(preprocessed_img).flatten()
    normalized_result = result / norm(result)

    return normalized_result


def recommend(features, features_list):
    neighbors = NearestNeighbors(
        n_neighbors=6,
        algorithm='brute',
        metric='euclidean'
    )

    neighbors.fit(features_list)

    distances, indices = neighbors.kneighbors([features])

    return indices


uploaded_file = st.file_uploader("Choose an image")

if uploaded_file is not None:

    if save_uploaded_file(uploaded_file):

        display_image = Image.open(uploaded_file)
        st.image(
            display_image,
            caption='Uploaded Image',
            use_container_width=True
        )

        uploaded_image_path = BASE_DIR / 'uploads' / uploaded_file.name

        features = feature_extraction(
            str(uploaded_image_path),
            model
        )

        indices = recommend(features, features_list)

        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            st.image(get_image_path(filenames[indices[0][0]]))

        with col2:
            st.image(get_image_path(filenames[indices[0][1]]))

        with col3:
            st.image(get_image_path(filenames[indices[0][2]]))

        with col4:
            st.image(get_image_path(filenames[indices[0][3]]))

        with col5:
            st.image(get_image_path(filenames[indices[0][4]]))

    else:
        st.error('unable to save uploaded image')

else:
    st.header('Upload an image')
