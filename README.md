# Fashion Recommendation System 👗

An AI-powered Fashion Recommendation System built using Python, Streamlit, and Deep Learning.

## Project Overview
This application recommends visually similar fashion products based on an uploaded image using a pretrained ResNet50 model and K-Nearest Neighbors.

## Technologies Used
- Python
- Streamlit
- TensorFlow / Keras
- ResNet50
- NumPy
- Scikit-learn
- Pillow
- Hugging Face

## How It Works
1. Upload a fashion image.
2. ResNet50 extracts image features.
3. Features are normalized.
4. K-Nearest Neighbors finds visually similar products.
5. The application displays five recommended fashion images.

## Model Assets
The precomputed image embeddings are hosted separately on Hugging Face to keep this GitHub repository lightweight.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Author
Akshay Yadav
