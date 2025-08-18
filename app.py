# streamlit_app.py
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image


# Load Model
model = tf.keras.models.load_model("best_model.h5")

# Updated 12 classes
class_names = [
    'battery', 'biological', 'brown-glass', 'cardboard', 'clothes',
    'green-glass', 'metal', 'paper', 'plastic', 'shoes', 'trash', 'white-glass'
]

# Sidebar Navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Introduction", "Prediction"])

# Introduction
if page == "Introduction":
    st.title("Garbage Classification App")
    st.markdown("""
    Welcome to the **Garbage Classification App**!  

    This system uses a **deep learning model** trained to classify waste into **12 categories**:  
    - Battery  
    - Biological  
    - Brown Glass  
    - Cardboard  
    - Clothes  
    - Green Glass  
    - Metal  
    - Paper  
    - Plastic  
    - Shoes  
    - Trash  
    - White Glass  

    ### Why This App?
    Proper waste segregation is essential for:  
    -  **Environmental sustainability**  
    -  **Efficient recycling and waste management**  
    -  **Education & awareness**  
    """)

# Prediction
elif page == "Prediction":
    st.title("Garbage Classification - Prediction")
    st.write("Upload an image of waste to classify into one of 12 categories.")

    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        img = Image.open(uploaded_file).convert("RGB")
        st.image(img, caption="Uploaded Image", use_column_width=True)

        # Preprocess image
        img = img.resize((224, 224))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)  # add batch dimension

        # Predict
        predictions = model.predict(img_array)
        predicted_class = class_names[np.argmax(predictions)]
        confidence = np.max(predictions) * 100

        st.write(f"### Prediction: {predicted_class} ({confidence:.2f}% confidence)")

        # Show top-3 predictions
        st.write("#### Top-3 Predictions:")
        top_indices = predictions[0].argsort()[-3:][::-1]
        for i in top_indices:
            st.write(f"- {class_names[i]}: {predictions[0][i]*100:.2f}%")
