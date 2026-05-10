import streamlit as st
import numpy as np
import joblib
import tensorflow as tf
from tensorflow.keras.applications.densenet import preprocess_input
from tensorflow.keras.preprocessing import image
from PIL import Image
import os

# -----------------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------------
st.set_page_config(
    page_title="Kidney Stone Detection System",
    page_icon="🩺",
    layout="centered"
)

st.title("🩻 Kidney Stone Detection Web App")
st.write("Upload a **CT Scan Image** to detect whether it shows a **Normal Kidney, Cyst, Tumor, or Stone.**")

# -----------------------------------------------
# MODEL LOADING SECTION
# -----------------------------------------------
@st.cache_resource
def load_model():
    model_paths = [
        "kidney_stone_full_pipeline.pkl",
        "kidney_stone_hybrid_model.pkl"
    ]
    
    for path in model_paths:
        if os.path.exists(path):
            try:
                model = joblib.load(path)
                st.success(f"✅ Loaded model: {os.path.basename(path)}")
                return model
            except Exception as e:
                st.warning(f"⚠️ Could not load {path}: {e}")
    st.error("❌ No valid model file found. Please upload your model .pkl file into this project folder.")
    return None

# Load model once and cache it
model = load_model()

# -----------------------------------------------
# FEATURE EXTRACTOR CACHE - FIX FOR THE WEIGHT ISSUE
# -----------------------------------------------
@st.cache_resource
def load_feature_extractor(_model_dict):
    """Load and cache the feature extractor to avoid reconstruction issues"""
    try:
        feature_extractor_config = _model_dict.get("feature_extractor_config", 
                                                 _model_dict.get("cnn_config", 
                                                               _model_dict.get("model_config", None)))
        
        feature_extractor_weights = _model_dict.get("feature_extractor_weights", 
                                                  _model_dict.get("cnn_weights", 
                                                                _model_dict.get("model_weights", None)))
        
        if feature_extractor_config is not None and feature_extractor_weights is not None:
            # Clear any existing session to avoid conflicts
            tf.keras.backend.clear_session()
            
            # Rebuild the feature extractor
            feature_extractor = tf.keras.models.Model.from_config(feature_extractor_config)
            feature_extractor.set_weights(feature_extractor_weights)
            
            st.write("✅ Feature extractor loaded and cached successfully")
            return feature_extractor
        else:
            st.error("❌ Could not find feature extractor components in model")
            return None
    except Exception as e:
        st.error(f"❌ Error loading feature extractor: {e}")
        return None

# -----------------------------------------------
# IMAGE PREPROCESSING FUNCTION
# -----------------------------------------------
def preprocess_image(uploaded_image):
    img = Image.open(uploaded_image).convert("RGB")
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    return img, img_array

# -----------------------------------------------
# PREDICTION FUNCTION (FIXED FOR MULTIPLE PREDICTIONS)
# -----------------------------------------------
def predict(_model, img_array):
    st.write("🔍 Starting prediction process...")
    
    # Check if model contains feature extractor (Hybrid CNN + SVM)
    if isinstance(_model, dict):
        try:
            # st.write("🔄 Processing dictionary model...")
            
            # Get components from dictionary
            classifier = _model.get("svm_model", 
                                  _model.get("classifier", 
                                           _model.get("svm_classifier", 
                                                     _model.get("model", None))))
            
            class_names = _model.get("class_names", 
                                   _model.get("classes", 
                                            _model.get("target_names", 
                                                      ["Normal", "Cyst", "Tumor", "Stone"])))
            
            # Use the cached feature extractor
            feature_extractor = load_feature_extractor(_model)
            
            if feature_extractor is not None and classifier is not None:
                # st.write("🔄 Extracting features...")
                features = feature_extractor.predict(img_array, verbose=0)
                
                # st.write("🔄 Making prediction with classifier...")
                preds = classifier.predict(features)
                
                if class_names is not None and len(class_names) > 0:
                    label = class_names[int(preds[0])]
                else:
                    label = f"Class {int(preds[0])}"
                
                # st.success("✅ Hybrid model prediction completed!")
                return label
            else:
                # st.error("❌ Missing feature extractor or classifier")
                return None

        except Exception as e:
            st.error(f"❌ Error during dictionary model prediction: {str(e)}")
            return None

    # If it's a standard scikit-learn style model with predict method
    elif hasattr(_model, 'predict'):
        try:
            st.write("🔄 Using standard model prediction...")
            
            # Handle different input shapes
            if len(img_array.shape) == 4:  # Batch, height, width, channels
                if img_array.shape[1:] == (224, 224, 3):  # CNN expects this shape
                    preds = _model.predict(img_array)
                else:
                    # Flatten for traditional ML models
                    img_array_flat = img_array.reshape((img_array.shape[0], -1))
                    preds = _model.predict(img_array_flat)
            else:
                preds = _model.predict(img_array)
            
            # Handle different prediction output formats
            if preds.ndim > 1 and preds.shape[1] > 1:
                # Probability output, take argmax
                final_pred = np.argmax(preds, axis=1)[0]
            else:
                # Direct class prediction
                final_pred = int(preds[0])
            
            # Try to get class names from various common attributes
            class_names = None
            for attr_name in ['classes_', 'class_names', '_classes', 'classes']:
                if hasattr(_model, attr_name):
                    class_names = getattr(_model, attr_name)
                    break
            
            if class_names is not None and len(class_names) > final_pred:
                label = class_names[final_pred]
            else:
                label = f"Class {final_pred}"
            
            st.success("✅ Standard model prediction completed!")
            return label
            
        except Exception as e:
            st.error(f"❌ Prediction failed with standard model: {e}")
            # Try one more time with flattened input
            try:
                st.write("🔄 Retrying with flattened input...")
                img_array_flat = img_array.reshape((1, -1))
                preds = _model.predict(img_array_flat)
                label = f"Class {int(preds[0])}"
                return label
            except Exception as e2:
                st.error(f"❌ Retry also failed: {e2}")
                return None

    # If model is a TensorFlow/Keras model
    elif hasattr(_model, 'predict_on_batch') or (hasattr(_model, '__class__') and 'keras' in str(_model.__class__).lower()):
        try:
            st.write("🔄 Using TensorFlow/Keras model prediction...")
            preds = _model.predict(img_array)
            
            if preds.ndim > 1 and preds.shape[1] > 1:
                final_pred = np.argmax(preds, axis=1)[0]
            else:
                final_pred = int(preds[0] > 0.5) if preds.shape[1] == 1 else int(preds[0])
            
            # Try to get class names
            class_names = getattr(_model, 'class_names', None)
            if class_names is not None and len(class_names) > final_pred:
                label = class_names[final_pred]
            else:
                label = f"Class {final_pred}"
            
            st.success("✅ TensorFlow model prediction completed!")
            return label
            
        except Exception as e:
            st.error(f"❌ TensorFlow model prediction failed: {e}")
            return None

    # If model type is not recognized
    else:
        st.error(f"❌ Unsupported model type: {type(_model)}")
        return None

# -----------------------------------------------
# MAIN UI SECTION
# -----------------------------------------------
uploaded_image = st.file_uploader("📤 Upload CT Scan Image", type=["jpg", "jpeg", "png"])

if uploaded_image is not None:
    img, img_array = preprocess_image(uploaded_image)
    st.image(uploaded_image, caption="Uploaded Image", use_container_width=True)
    st.write("✅ Image preprocessed successfully.")
    st.write(f"📊 Image array shape: {img_array.shape}")

    if model:
        if st.button("🔍 Predict"):
            with st.spinner("Analyzing image..."):
                # Clear TensorFlow session before each prediction to avoid conflicts
                tf.keras.backend.clear_session()
                
                label = predict(model, img_array)
                if label:
                    st.success(f"### 🧠 Prediction Result: **{label}**")
                else:
                    st.warning("⚠️ Unable to predict. Please verify your model and image.")

# -----------------------------------------------
# TROUBLESHOOTING SECTION
# -----------------------------------------------
# with st.expander("🔧 Troubleshooting Help"):
#     st.write("""
#     **Common Issues and Solutions:**
    
#     1. **Multiple Prediction Issue (FIXED):** 
#        - The feature extractor is now cached and properly managed
#        - TensorFlow session is cleared between predictions
#        - No more weight setting conflicts
    
#     2. **Model Format Issues:** 
#        - Ensure your .pkl file contains a valid scikit-learn, TensorFlow, or hybrid model
    
#     3. **Image Processing:**
#        - Images should be CT scans in JPG, JPEG, or PNG format
#        - The model expects 224x224 RGB images
    
#     **If you still face issues:**
#     - Restart the Streamlit app completely
#     - Check that your model file is not corrupted
#     - Ensure all dependencies are properly installed
#     """)

# -----------------------------------------------
# CLEANUP SECTION
# -----------------------------------------------
def cleanup():
    """Cleanup function to clear TensorFlow session"""
    tf.keras.backend.clear_session()

# Register cleanup when the app is stopped
import atexit
atexit.register(cleanup)

# -----------------------------------------------
# FOOTER
# -----------------------------------------------
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "Developed by <b>Mummadisetty Vignesh</b> | Kidney Stone Detection using Hybrid CNN + SVM"
    "</div>",
    unsafe_allow_html=True
)