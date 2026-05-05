# H.A.R.N. - Complete Workflow Documentation

## Project Overview
**H.A.R.N.** (Image Classification Using CNN for identifying Plant Nutrient Deficiencies) is a deep learning-based system that automatically classifies plant images into four categories:
- **Healthy**: Plants with no nutrient deficiencies
- **N_Deficiency**: Nitrogen deficiency
- **P_Deficiency**: Phosphorus deficiency  
- **K_Deficiency**: Potassium deficiency

---

## Complete System Workflow

### Phase 1: Data Collection & Preparation

```
1. Dataset Collection
   └──> Plant images collected from various sources
   └──> Images organized into 4 folders:
        ├── Healthy/
        ├── N_Deficiency/
        ├── P_Deficiency/
        └── K_Deficiency/

2. Data Preprocessing
   └──> Image resizing to 224x224 pixels (standard CNN input size)
   └──> Data normalization (pixel values scaled to 0-1 range)
   └──> Data augmentation (rotation, flipping, zooming) to increase dataset size
   └──> Train/Validation/Test split (typically 70/15/15 or 80/10/10)
```

### Phase 2: Model Development & Training

```
1. Model Architecture Selection
   └──> Experimented with multiple architectures:
        ├── Xception (93% accuracy) ⭐ Best Model
        ├── VGG (92% F2 Score)

2. Transfer Learning Approach
   └──> Used pre-trained models (ImageNet weights)
   └──> Fine-tuned on plant nutrient deficiency dataset
   └──> Added custom classification head for 4 classes

3. Training Process
   └──> Model compiled with optimizer (Adam/SGD)
   └──> Loss function: Categorical Crossentropy
   └──> Callbacks:
        ├── EarlyStopping (prevents overfitting)
        └── ModelCheckpoint (saves best weights)
   └──> Training for multiple epochs
   └──> Validation monitoring

4. Model Evaluation
   └──> Test set evaluation
   └──> Metrics calculated:
        ├── Accuracy
        ├── Precision
        ├── Recall
        ├── F1 Score
        └── Confusion Matrix
   └──> Best model saved as weights.hdf5
```

### Phase 3: Deployment Pipeline

```
1. Model Loading
   └──> weights.hdf5 loaded using Keras
   └──> Model cached in Streamlit for performance

2. Prediction Pipeline (predictions.py)
   └──> Step 1: Image Upload
        └──> User uploads image via Streamlit interface
        └──> Image validation (PNG, JPG, JPEG formats)
   
   └──> Step 2: Image Preprocessing
        └──> Image resized to 224x224 pixels
        └──> Converted to array format
        └──> Expanded dimensions for batch processing
        └──> Normalized (if required by model)
   
   └──> Step 3: Prediction
        └──> Preprocessed image fed to CNN model
        └──> Model outputs probability scores for 4 classes
        └──> Class with highest probability selected
   
   └──> Step 4: Result Display
        └──> Predicted class displayed to user
        └──> Image shown with prediction
```

### Phase 4: User Interface (Streamlit App)

```
1. Application Launch
   └──> Run: streamlit run predictions.py
   └──> Web interface opens in browser

2. User Interaction Flow
   └──> User sees H.A.R.N. title and description
   └──> User uploads plant image
   └──> User clicks "Predict" button
   └──> System processes image
   └──> Result displayed: "Healthy", "N_Deficiency", "P_Deficiency", or "K_Deficiency"
```

---

## Technical Architecture

### Components

1. **Preprocessor Class** (predictions.py)
   - Converts PIL Image to numpy array
   - Expands dimensions for batch processing
   - Implements scikit-learn Transformer interface

2. **Predictor Class** (predictions.py)
   - Loads trained Keras model
   - Performs inference
   - Maps probabilities to class labels

3. **Pipeline** (predictions.py)
   - Combines Preprocessor and Predictor
   - Uses scikit-learn Pipeline for modularity
   - Ensures consistent data flow

4. **Streamlit Interface**
   - File uploader widget
   - Image display
   - Prediction button
   - Result display

---

## File Structure

```
HARN/
├── predictions.py          # Main Streamlit application
├── weights.hdf5           # Trained model weights (best model)
├── requirements.txt       # Python dependencies
├── Notebooks/
│   ├── Xception 93%.ipynb      # Xception model training
│   ├── VGG 92% F2 Score.ipynb  # VGG model training
│   ├── Inception V3.ipynb      # Inception V3 training
│   └── Custom Model.ipynb      # Custom CNN training
├── WORKFLOW.md            # This file
└── PRESENTATION_GUIDE.md  # Detailed explanation guide
```

---

## Data Flow Diagram

```
User Uploads Image
        ↓
[Image File: PNG/JPG/JPEG]
        ↓
Image Loading (PIL)
        ↓
Resize to 224x224
        ↓
Convert to Array
        ↓
Expand Dimensions [1, 224, 224, 3]
        ↓
Preprocessing Pipeline
        ↓
CNN Model (Xception)
        ↓
Output: [P_prob, Healthy_prob, N_prob, K_prob]
        ↓
Argmax → Select Highest Probability
        ↓
Display Result: "Healthy" / "N_Deficiency" / "P_Deficiency" / "K_Deficiency"
```

---

## Model Performance

- **Best Model**: Xception Architecture
- **Accuracy**: 93%
- **Classes**: 4 (Healthy, N_Deficiency, P_Deficiency, K_Deficiency)
- **Input Size**: 224x224x3 (RGB images)
- **Framework**: TensorFlow/Keras

---

## Usage Instructions

### Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Ensure weights.hdf5 is in the project root
```

### Running the Application
```bash
streamlit run predictions.py
```

### Making Predictions
1. Open the Streamlit app in browser
2. Click "Upload Images" button
3. Select a plant image (PNG, JPG, or JPEG)
4. Click "Predict" button
5. View the classification result

---

## Key Technologies

- **Deep Learning**: TensorFlow, Keras
- **Transfer Learning**: Pre-trained models (Xception, VGG, Inception)
- **Web Framework**: Streamlit
- **Image Processing**: PIL, OpenCV, Keras Preprocessing
- **Machine Learning Pipeline**: scikit-learn
- **Data Science**: NumPy, Pandas

---

## Future Enhancements

- [ ] Batch prediction for multiple images
- [ ] Confidence score display
- [ ] Model explainability (Grad-CAM visualization)
- [ ] Mobile app deployment
- [ ] Real-time camera integration
- [ ] Multi-language support
- [ ] Historical prediction tracking
