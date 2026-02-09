# app.py - Complete corrected version with proper prediction handling
from flask import Flask, render_template, request, jsonify, send_from_directory
import pandas as pd
import joblib
import json
import numpy as np
import os
import traceback
import time
from datetime import datetime
from sklearn.pipeline import Pipeline

# Initialize Flask app
app = Flask(__name__,
            static_folder='static',
            static_url_path='/static',
            template_folder='templates')

app.config['SECRET_KEY'] = 'car-crash-predictor-secret-key-2024'

# Define BinaryEncoder class BEFORE loading the model
class BinaryEncoder:
    def __init__(self):
        self.mappings = {
            'Airbag Deployed': {'No': 0, 'Yes': 1},
            'Seatbelt Used': {'No': 0, 'Yes': 1},
            'Brake Condition': {'Worn out': 0, 'Good': 1},
            'Tire Condition': {'Worn out': 0, 'Good': 1}
        }
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            X_transformed = X.copy()
            for col in X_transformed.columns:
                if col in self.mappings:
                    X_transformed[col] = X_transformed[col].map(self.mappings[col])
            return X_transformed
        return X

# Global variables
model = None
meta = None
model_is_pipeline = False
categorical_features = []
binary_features = []
numeric_features = []
all_features = []

def load_model():
    """Load the ML model and metadata"""
    global model, meta, model_is_pipeline
    global categorical_features, binary_features, numeric_features, all_features
    
    print("=" * 60)
    print("🔧 INITIALIZING CAR CRASH SEVERITY PREDICTOR")
    print("=" * 60)
    
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(base_dir, 'models', 'car_crash_model.pkl')
        metadata_path = os.path.join(base_dir, 'models', 'model_metadata.json')
        
        print(f"📁 Current directory: {os.getcwd()}")
        print(f"📁 Base directory: {base_dir}")
        print(f"📁 Model path: {model_path}")
        print(f"📁 Metadata path: {metadata_path}")
        
        # Check if files exist
        print(f"\n🔍 Checking files...")
        print(f"  Model exists: {os.path.exists(model_path)}")
        print(f"  Metadata exists: {os.path.exists(metadata_path)}")
        
        if not os.path.exists(model_path):
            print(f"❌ ERROR: Model file not found at {model_path}")
            print(f"❌ Please check if car_crash_model.pkl exists in models/ folder")
            model = None
            return False
        
        if not os.path.exists(metadata_path):
            print(f"❌ ERROR: Metadata file not found at {metadata_path}")
            print(f"❌ Please create a model_metadata.json file in models/ folder")
            meta = None
            return False
        
        # Load model
        print(f"\n📦 Loading model...")
        try:
            model = joblib.load(model_path)
            print(f"✅ Model loaded successfully")
            print(f"📦 Model type: {type(model)}")
        except Exception as e:
            print(f"❌ ERROR loading model: {e}")
            print(traceback.format_exc())
            model = None
            return False
        
        # Check if it's a Pipeline
        model_is_pipeline = isinstance(model, Pipeline)
        print(f"📦 Is Pipeline: {model_is_pipeline}")
        
        if model_is_pipeline:
            print(f"📦 Pipeline steps:")
            for i, (name, step) in enumerate(model.steps, 1):
                print(f"  {i}. {name}: {type(step).__name__}")
        
        # Load metadata
        print(f"\n📄 Loading metadata...")
        try:
            with open(metadata_path, 'r') as f:
                meta = json.load(f)
            print(f"✅ Metadata loaded successfully")
        except Exception as e:
            print(f"❌ ERROR loading metadata: {e}")
            print(f"⚠️ Creating default metadata structure")
            meta = {}
        
        # Check metadata structure and set defaults if needed
        if not isinstance(meta, dict):
            print(f"⚠️ Metadata is not a dictionary, resetting")
            meta = {}
        
        # Ensure required keys exist
        if 'preprocessing_info' not in meta:
            print(f"⚠️ No preprocessing_info in metadata, creating default")
            meta['preprocessing_info'] = {
                'numeric_features': [
                    'Crash Speed (km/h)', 'Impact Angle (degrees)', 'Driver Age',
                    'Driver Experience (years)', 'Visibility Distance (m)', 
                    'Vehicle Age (years)', 'Alcohol Level (BAC%)'
                ],
                'categorical_features': [
                    'Weather Conditions', 'Road Conditions', 'Crash Type',
                    'Vehicle Type', 'Distraction Level', 'Time of Day', 
                    'Traffic Density'
                ],
                'binary_features': [
                    'Airbag Deployed', 'Seatbelt Used', 'Brake Condition', 
                    'Tire Condition'
                ],
                'all_features': [
                    'Crash Speed (km/h)', 'Impact Angle (degrees)', 'Driver Age',
                    'Driver Experience (years)', 'Visibility Distance (m)', 
                    'Vehicle Age (years)', 'Alcohol Level (BAC%)',
                    'Weather Conditions', 'Road Conditions', 'Crash Type',
                    'Vehicle Type', 'Distraction Level', 'Time of Day', 
                    'Traffic Density', 'Airbag Deployed', 'Seatbelt Used',
                    'Brake Condition', 'Tire Condition'
                ]
            }
        
        if 'model_info' not in meta:
            print(f"⚠️ No model_info in metadata, creating default")
            meta['model_info'] = {
                'target_classes': ['Fatal', 'Minor Injury', 'Severe Injury'],
                'model_type': type(model).__name__,
                'training_date': '2024-01-01'
            }
        
        # Extract feature lists
        prep_info = meta['preprocessing_info']
        numeric_features = prep_info.get('numeric_features', [])
        categorical_features = prep_info.get('categorical_features', [])
        binary_features = prep_info.get('binary_features', [])
        all_features = prep_info.get('all_features', [])
        
        print(f"\n📊 Features loaded:")
        print(f"  Numeric: {len(numeric_features)} features")
        print(f"  Categorical: {len(categorical_features)} features")
        print(f"  Binary: {len(binary_features)} features")
        print(f"  Total: {len(all_features)} features")
        
        # Show sample features
        if numeric_features:
            print(f"  Sample numeric: {numeric_features[:3]}...")
        if categorical_features:
            print(f"  Sample categorical: {categorical_features[:3]}...")
        if binary_features:
            print(f"  Binary features: {binary_features}")
        
        # Show model info
        model_info = meta['model_info']
        print(f"\n🤖 Model info:")
        print(f"  Target classes: {model_info.get('target_classes', [])}")
        print(f"  Model type: {model_info.get('model_type', 'Unknown')}")
        print(f"  Training date: {model_info.get('training_date', 'Unknown')}")
        
        print("\n" + "=" * 60)
        print("🚀 INITIALIZATION COMPLETE")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"❌ CRITICAL ERROR in load_model: {str(e)}")
        print(traceback.format_exc())
        model = None
        meta = {}
        return False

# Load model on startup
model_loaded = load_model()

@app.route('/')
def index():
    """Render the main page"""
    if not model_loaded:
        error_msg = "Model could not be loaded. Please check server logs."
        print(f"⚠️ {error_msg}")
        return render_template('index.html', 
                             error=error_msg,
                             model_loaded=False)
    
    return render_template('index.html', 
                         model_loaded=True,
                         model_type="Pipeline" if model_is_pipeline else type(model).__name__ if model else "Unknown")

def get_default_value(feature_name):
    """Get sensible default value for a feature"""
    feature_lower = feature_name.lower()
    
    # Numeric defaults
    if 'speed' in feature_lower:
        return 60.0
    elif 'age' in feature_lower:
        if 'driver' in feature_lower:
            return 35.0
        elif 'vehicle' in feature_lower:
            return 8.0
        else:
            return 30.0
    elif 'angle' in feature_lower:
        return 90.0
    elif 'experience' in feature_lower:
        return 10.0
    elif 'distance' in feature_lower or 'visibility' in feature_lower:
        return 100.0
    elif 'bac' in feature_lower or 'alcohol' in feature_lower:
        return 0.0
    
    # Categorical defaults
    elif 'weather' in feature_lower:
        return 'Clear'
    elif 'road' in feature_lower:
        return 'Dry'
    elif 'crash type' in feature_lower:
        return 'Frontal'
    elif 'vehicle type' in feature_lower:
        return 'Sedan'
    elif 'distraction' in feature_lower:
        return 'None'
    elif 'time of day' in feature_lower or 'time' in feature_lower:
        return 'Day'
    elif 'traffic' in feature_lower or 'density' in feature_lower:
        return 'Medium'
    
    # Binary defaults
    elif 'airbag' in feature_lower:
        return 'Yes'
    elif 'seatbelt' in feature_lower:
        return 'Yes'
    elif 'brake' in feature_lower:
        return 'Good'
    elif 'tire' in feature_lower:
        return 'Good'
    
    # Default fallback
    else:
        return 'Unknown'

def prepare_input_data(form_data):
    """Prepare form data for model prediction with exact matching"""
    print(f"📋 Preparing data from {len(form_data)} form fields")
    
    # Debug: Show all form data received
    print("📄 Form data received:")
    for key, value in form_data.items():
        print(f"  '{key}': {value}")
    
    # Create a DataFrame with all features initialized with safe defaults
    model_input = {}
    
    # First, set default values for all expected features
    for feature in all_features:
        model_input[feature] = get_default_value(feature)
    
    # Create comprehensive mapping from form field names to model feature names
    # This mapping should match what your frontend sends
    form_to_model_mapping = {
        # Numeric features
        'crash_speed': 'Crash Speed (km/h)',
        'crash_speed_km_h': 'Crash Speed (km/h)',
        'impact_angle': 'Impact Angle (degrees)',
        'driver_age': 'Driver Age',
        'driver_experience': 'Driver Experience (years)',
        'visibility_distance': 'Visibility Distance (m)',
        'vehicle_age': 'Vehicle Age (years)',
        'alcohol_level': 'Alcohol Level (BAC%)',
        
        # Categorical features
        'weather_conditions': 'Weather Conditions',
        'weather': 'Weather Conditions',
        'road_conditions': 'Road Conditions',
        'road': 'Road Conditions',
        'crash_type': 'Crash Type',
        'vehicle_type': 'Vehicle Type',
        'distraction_level': 'Distraction Level',
        'time_of_day': 'Time of Day',
        'traffic_density': 'Traffic Density',
        'traffic': 'Traffic Density',
        
        # Binary features
        'airbag_deployed': 'Airbag Deployed',
        'airbag': 'Airbag Deployed',
        'seatbelt_used': 'Seatbelt Used',
        'seatbelt': 'Seatbelt Used',
        'brake_condition': 'Brake Condition',
        'brake': 'Brake Condition',
        'tire_condition': 'Tire Condition',
        'tire': 'Tire Condition'
    }
    
    # Also add direct mappings for any exact model feature names
    for feature in all_features:
        # Create simple version
        simple = feature.lower().replace('(', '').replace(')', '').replace(' ', '_').replace('%', '')
        form_to_model_mapping[simple] = feature
    
    # Apply form data
    matched_fields = 0
    for form_field, value in form_data.items():
        # Clean form field name
        clean_form_field = form_field.lower().strip().replace('-', '_')
        
        # Remove common prefixes
        clean_form_field = clean_form_field.replace('input_', '').replace('field_', '')
        
        # Try to find matching model feature
        matched = False
        
        # Try exact match in mapping
        if clean_form_field in form_to_model_mapping:
            model_feature = form_to_model_mapping[clean_form_field]
            model_input[model_feature] = value
            matched = True
            matched_fields += 1
            print(f"  ✅ Direct match: '{form_field}' -> '{model_feature}': {value}")
        else:
            # Try to find by partial match
            for model_feature in all_features:
                model_simple = model_feature.lower().replace('(', '').replace(')', '').replace(' ', '_')
                if clean_form_field in model_simple or model_simple in clean_form_field:
                    model_input[model_feature] = value
                    matched = True
                    matched_fields += 1
                    print(f"  ✅ Partial match: '{form_field}' -> '{model_feature}': {value}")
                    break
        
        if not matched:
            print(f"  ⚠️ Form field '{form_field}' not matched to any model feature")
    
    print(f"  Total matched fields: {matched_fields}/{len(form_data)}")
    
    # Create DataFrame
    df = pd.DataFrame([model_input])
    
    # CRITICAL: Ensure correct data types for the Pipeline
    for feature in df.columns:
        if feature in binary_features:
            # Convert to string and map values
            df[feature] = df[feature].astype(str)
            if feature == 'Airbag Deployed':
                df[feature] = df[feature].map({'yes': 'Yes', 'no': 'No', 'Yes': 'Yes', 'No': 'No'}).fillna('Yes')
            elif feature == 'Seatbelt Used':
                df[feature] = df[feature].map({'yes': 'Yes', 'no': 'No', 'Yes': 'Yes', 'No': 'No'}).fillna('Yes')
            elif feature == 'Brake Condition':
                df[feature] = df[feature].map({'good': 'Good', 'worn_out': 'Worn out', 'worn out': 'Worn out', 'Good': 'Good', 'Worn out': 'Worn out'}).fillna('Good')
            elif feature == 'Tire Condition':
                df[feature] = df[feature].map({'good': 'Good', 'worn_out': 'Worn out', 'worn out': 'Worn out', 'Good': 'Good', 'Worn out': 'Worn out'}).fillna('Good')
        
        elif feature in categorical_features:
            df[feature] = df[feature].astype(str)
        
        elif feature in numeric_features:
            # Convert to float, use default if conversion fails
            try:
                df[feature] = pd.to_numeric(df[feature], errors='coerce')
            except:
                df[feature] = get_default_value(feature)
            
            # Fill NaN with default
            if df[feature].isna().any():
                df[feature] = get_default_value(feature)
    
    # Ensure correct column order (IMPORTANT for Pipeline!)
    if all_features:
        # Add any missing columns
        for col in all_features:
            if col not in df.columns:
                df[col] = get_default_value(col)
        
        # Reorder columns to match training data order
        df = df[all_features]
    
    print(f"📊 Prepared data shape: {df.shape}")
    print(f"📋 Data preview (first 5 features):")
    for col in df.columns[:5]:
        print(f"  {col}: {df[col].iloc[0]} ({df[col].dtype})")
    
    # Debug: Check some critical values
    print(f"🔍 Checking critical safety features:")
    critical_features = ['Crash Speed (km/h)', 'Alcohol Level (BAC%)', 'Airbag Deployed', 'Seatbelt Used']
    for feat in critical_features:
        if feat in df.columns:
            print(f"  {feat}: {df[feat].iloc[0]}")
    
    return df

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    start_time = time.time()
    
    try:
        if model is None:
            return jsonify({
                'success': False,
                'error': 'Model not loaded. Please restart the server.',
                'timestamp': datetime.now().isoformat()
            }), 503
        
        data = request.get_json()
        if not data:
            return jsonify({
                'success': False,
                'error': 'No data provided',
                'timestamp': datetime.now().isoformat()
            }), 400
        
        print(f"\n📥 Received {len(data)} form fields:")
        for key, value in data.items():
            print(f"  {key}: {value}")
        
        # Prepare input data
        input_df = prepare_input_data(data)
        
        print(f"🔮 Making prediction with data shape: {input_df.shape}")
        print(f"📦 Using Pipeline: {model_is_pipeline}")
        
        # Make prediction
        try:
            prediction = model.predict(input_df)
            print(f"✅ Prediction made successfully")
        except Exception as predict_error:
            print(f"❌ Prediction error: {predict_error}")
            print(traceback.format_exc())
            return jsonify({
                'success': False,
                'error': f'Prediction failed: {str(predict_error)}',
                'timestamp': datetime.now().isoformat()
            }), 500
        
        # Handle prediction result
        if isinstance(prediction, (np.ndarray, list)):
            prediction_raw = prediction[0]
        else:
            prediction_raw = prediction
        
        print(f"🎯 Raw prediction value: {prediction_raw} (type: {type(prediction_raw)})")
        
        # Get target classes from metadata
        target_classes = meta.get('model_info', {}).get('target_classes', ['Fatal', 'Minor Injury', 'Severe Injury'])
        print(f"📊 Target classes: {target_classes}")
        
        # Convert to label - IMPORTANT: Assuming 0=Fatal, 1=Minor Injury, 2=Severe Injury
        # Based on your training code, XGBoost encodes alphabetically: Fatal=0, Minor Injury=1, Severe Injury=2
        if isinstance(prediction_raw, (int, np.integer)):
            prediction_idx = int(prediction_raw)
            if 0 <= prediction_idx < len(target_classes):
                final_label = target_classes[prediction_idx]
            else:
                final_label = f"Class_{prediction_raw}"
        else:
            final_label = str(prediction_raw)
        
        print(f"✅ Prediction label: {final_label}")
        
        # Determine risk level based on prediction
        final_label_lower = final_label.lower()
        
        if 'fatal' in final_label_lower:
            risk_level = "high"
            risk_color = "danger"
            risk_score = 90
        elif 'severe' in final_label_lower:
            risk_level = "moderate"
            risk_color = "warning"
            risk_score = 65
        elif 'minor' in final_label_lower:
            risk_level = "low"
            risk_color = "success"
            risk_score = 30
        else:
            risk_level = "info"
            risk_color = "info"
            risk_score = 50
        
        # Get confidence and probabilities if available
        confidence = 0.85
        probabilities = None
        
        if hasattr(model, 'predict_proba'):
            try:
                proba = model.predict_proba(input_df)[0]
                confidence = float(max(proba))
                probabilities = {}
                for i, class_name in enumerate(target_classes):
                    probabilities[class_name] = float(proba[i])
                print(f"📈 Confidence: {confidence:.2%}")
                print(f"📊 Probabilities: {probabilities}")
            except Exception as proba_error:
                print(f"⚠️ Could not get probabilities: {proba_error}")
        
        response_time = time.time() - start_time
        
        response = {
            'success': True,
            'prediction': final_label,
            'raw_prediction': int(prediction_raw) if isinstance(prediction_raw, (int, np.integer)) else str(prediction_raw),
            'risk_level': risk_level,
            'risk_color': risk_color,
            'risk_score': risk_score,
            'confidence': confidence,
            'probabilities': probabilities,
            'response_time': round(response_time, 3),
            'timestamp': datetime.now().isoformat(),
            'features_used': input_df.shape[1],
            'model_type': 'Pipeline' if model_is_pipeline else 'Classifier',
            'target_classes': target_classes
        }
        
        return jsonify(response)
        
    except Exception as e:
        error_msg = f'Prediction failed: {str(e)}'
        print(f"❌ {error_msg}")
        print(traceback.format_exc())
        
        return jsonify({
            'success': False,
            'error': error_msg,
            'timestamp': datetime.now().isoformat()
        }), 500

@app.route('/features', methods=['GET'])
def get_features():
    """Get feature information for the form"""
    try:
        print(f"\n📡 /features endpoint called at {datetime.now().isoformat()}")
        print(f"  Model loaded: {model is not None}")
        print(f"  Metadata loaded: {meta is not None}")
        
        # If model or metadata not loaded, try to load them
        if model is None or meta is None:
            print(f"⚠️ Model or metadata not loaded, attempting to reload...")
            load_model()
        
        if model is None:
            print(f"❌ Model still not loaded after retry")
            return jsonify({
                'success': False,
                'error': 'Model not loaded. Check server logs.',
                'timestamp': datetime.now().isoformat()
            }), 503
        
        # Ensure metadata has required structure
        if 'preprocessing_info' not in meta:
            print(f"⚠️ No preprocessing_info in metadata, creating default")
            meta['preprocessing_info'] = {
                'numeric_features': numeric_features,
                'categorical_features': categorical_features,
                'binary_features': binary_features,
                'all_features': all_features
            }
        
        if 'model_info' not in meta:
            print(f"⚠️ No model_info in metadata, creating default")
            meta['model_info'] = {
                'target_classes': ['Fatal', 'Minor Injury', 'Severe Injury'],
                'model_type': type(model).__name__,
                'training_date': '2024-01-01'
            }
        
        # Get features from metadata
        prep_info = meta['preprocessing_info']
        
        numeric_features_list = prep_info.get('numeric_features', numeric_features)
        categorical_features_list = prep_info.get('categorical_features', categorical_features)
        binary_features_list = prep_info.get('binary_features', binary_features)
        
        print(f"📊 Features to serve:")
        print(f"  Numeric: {len(numeric_features_list)}")
        print(f"  Categorical: {len(categorical_features_list)}")
        print(f"  Binary: {len(binary_features_list)}")
        
        # Create simple field names for the form - IMPORTANT: This must match prepare_input_data mapping
        def create_simple_name(feature_name):
            """Convert 'Crash Speed (km/h)' to 'crash_speed'"""
            # Remove units in parentheses and special characters
            simple = feature_name.split('(')[0].strip()
            # Replace spaces with underscores and lowercase
            return simple.lower().replace(' ', '_').replace('-', '_').replace('/', '')
        
        # Create form field configuration
        numeric_config = []
        for feature in numeric_features_list:
            simple_name = create_simple_name(feature)
            numeric_config.append({
                'name': simple_name,
                'display': feature,
                'type': 'number',
                'min': get_min_value(feature),
                'max': get_max_value(feature),
                'step': get_step_value(feature),
                'default': get_default_value(feature)
            })
        
        categorical_config = []
        for feature in categorical_features_list:
            simple_name = create_simple_name(feature)
            options = get_category_options(feature)
            categorical_config.append({
                'name': simple_name,
                'display': feature,
                'type': 'select',
                'options': options,
                'default': options[0] if options else ''
            })
        
        binary_config = []
        for feature in binary_features_list:
            simple_name = create_simple_name(feature)
            options = get_binary_options(feature)
            binary_config.append({
                'name': simple_name,
                'display': feature,
                'type': 'radio',
                'options': options,
                'default': options[0] if options else ''
            })
        
        # Build response
        response = {
            'success': True,
            'model_is_pipeline': model_is_pipeline,
            'features': {
                'numeric': numeric_config,
                'categorical': categorical_config,
                'binary': binary_config
            },
            'feature_counts': {
                'total': len(numeric_features_list) + len(categorical_features_list) + len(binary_features_list),
                'numeric': len(numeric_features_list),
                'categorical': len(categorical_features_list),
                'binary': len(binary_features_list)
            },
            'model_info': meta.get('model_info', {}),
            'timestamp': datetime.now().isoformat()
        }
        
        print(f"📤 Sending features response")
        print(f"  Total features: {response['feature_counts']['total']}")
        
        return jsonify(response)
        
    except Exception as e:
        error_msg = f'Error getting features: {str(e)}'
        print(f"❌ {error_msg}")
        print(traceback.format_exc())
        
        return jsonify({
            'success': False,
            'error': error_msg,
            'timestamp': datetime.now().isoformat()
        }), 500

def get_min_value(feature_name):
    """Get minimum value for numeric feature"""
    feature_lower = feature_name.lower()
    if 'speed' in feature_lower:
        return 0
    elif 'age' in feature_lower:
        return 16
    elif 'angle' in feature_lower:
        return 0
    elif 'experience' in feature_lower:
        return 0
    elif 'distance' in feature_lower or 'visibility' in feature_lower:
        return 0
    elif 'bac' in feature_lower or 'alcohol' in feature_lower:
        return 0.0
    elif 'vehicle' in feature_lower and 'age' in feature_lower:
        return 0
    return 0

def get_max_value(feature_name):
    """Get maximum value for numeric feature"""
    feature_lower = feature_name.lower()
    if 'speed' in feature_lower:
        return 200
    elif 'age' in feature_lower:
        return 100
    elif 'angle' in feature_lower:
        return 180
    elif 'experience' in feature_lower:
        return 50
    elif 'distance' in feature_lower or 'visibility' in feature_lower:
        return 500
    elif 'bac' in feature_lower or 'alcohol' in feature_lower:
        return 0.3
    elif 'vehicle' in feature_lower and 'age' in feature_lower:
        return 30
    return 100

def get_step_value(feature_name):
    """Get step value for numeric feature"""
    feature_lower = feature_name.lower()
    if 'bac' in feature_lower or 'alcohol' in feature_lower:
        return 0.01
    return 1

def get_category_options(feature_name):
    """Get options for categorical feature"""
    feature_lower = feature_name.lower()
    if 'weather' in feature_lower:
        return ['Clear', 'Rain', 'Snow', 'Fog', 'Heavy Rain']
    elif 'road' in feature_lower:
        return ['Dry', 'Wet', 'Icy', 'Snowy', 'Muddy']
    elif 'crash' in feature_lower:
        return ['Frontal', 'Side', 'Rear', 'Rollover', 'Head-on']
    elif 'vehicle' in feature_lower:
        return ['Sedan', 'SUV', 'Truck', 'Motorcycle', 'Van']
    elif 'distraction' in feature_lower:
        return ['None', 'Phone', 'Eating', 'Radio', 'Passenger']
    elif 'time' in feature_lower:
        return ['Day', 'Night', 'Dawn', 'Dusk']
    elif 'traffic' in feature_lower:
        return ['Light', 'Medium', 'Heavy', 'Congested']
    return []

def get_binary_options(feature_name):
    """Get options for binary feature"""
    feature_lower = feature_name.lower()
    if 'airbag' in feature_lower:
        return ['Yes', 'No']
    elif 'seatbelt' in feature_lower:
        return ['Yes', 'No']
    elif 'brake' in feature_lower:
        return ['Good', 'Worn out']
    elif 'tire' in feature_lower:
        return ['Good', 'Worn out']
    return []

@app.route('/test_fatal', methods=['GET'])
def test_fatal():
    """Test endpoint with data that should predict 'Fatal'"""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 503
    
    # Test data that should cause fatal prediction
    test_data = {
        'crash_speed': 150.0,
        'impact_angle': 180.0,
        'driver_age': 75.0,
        'driver_experience': 1.0,
        'visibility_distance': 5.0,
        'vehicle_age': 25.0,
        'alcohol_level': 0.2,
        'weather_conditions': 'Heavy Rain',
        'road_conditions': 'Icy',
        'crash_type': 'Head-on',
        'vehicle_type': 'Motorcycle',
        'distraction_level': 'Phone',
        'time_of_day': 'Night',
        'traffic_density': 'Heavy',
        'airbag_deployed': 'No',
        'seatbelt_used': 'No',
        'brake_condition': 'Worn out',
        'tire_condition': 'Worn out'
    }
    
    # Prepare and predict
    input_df = prepare_input_data(test_data)
    
    # Make prediction
    try:
        prediction = model.predict(input_df)[0]
        target_classes = meta.get('model_info', {}).get('target_classes', ['Fatal', 'Minor Injury', 'Severe Injury'])
        
        if isinstance(prediction, (int, np.integer)):
            prediction_label = target_classes[prediction]
        else:
            prediction_label = str(prediction)
        
        return jsonify({
            'success': True,
            'test_data': test_data,
            'prediction': int(prediction),
            'prediction_label': prediction_label,
            'message': 'Test prediction completed'
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/test_minor', methods=['GET'])
def test_minor():
    """Test endpoint with data that should predict 'Minor Injury'"""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 503
    
    # Test data that should cause minor injury prediction
    test_data = {
        'crash_speed': 30.0,
        'impact_angle': 45.0,
        'driver_age': 35.0,
        'driver_experience': 10.0,
        'visibility_distance': 200.0,
        'vehicle_age': 5.0,
        'alcohol_level': 0.0,
        'weather_conditions': 'Clear',
        'road_conditions': 'Dry',
        'crash_type': 'Rear',
        'vehicle_type': 'Sedan',
        'distraction_level': 'None',
        'time_of_day': 'Day',
        'traffic_density': 'Light',
        'airbag_deployed': 'Yes',
        'seatbelt_used': 'Yes',
        'brake_condition': 'Good',
        'tire_condition': 'Good'
    }
    
    # Prepare and predict
    input_df = prepare_input_data(test_data)
    
    # Make prediction
    try:
        prediction = model.predict(input_df)[0]
        target_classes = meta.get('model_info', {}).get('target_classes', ['Fatal', 'Minor Injury', 'Severe Injury'])
        
        if isinstance(prediction, (int, np.integer)):
            prediction_label = target_classes[prediction]
        else:
            prediction_label = str(prediction)
        
        return jsonify({
            'success': True,
            'test_data': test_data,
            'prediction': int(prediction),
            'prediction_label': prediction_label,
            'message': 'Test prediction completed'
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    status = 'healthy' if model and meta else 'unhealthy'
    
    response = {
        'status': status,
        'model_loaded': model is not None,
        'model_type': 'Pipeline' if model_is_pipeline else type(model).__name__ if model else 'None',
        'metadata_loaded': meta is not None,
        'features_available': meta is not None and 'preprocessing_info' in meta,
        'feature_counts': {
            'total': len(all_features),
            'numeric': len(numeric_features),
            'categorical': len(categorical_features),
            'binary': len(binary_features)
        } if meta and 'preprocessing_info' in meta else {},
        'server_time': datetime.now().isoformat(),
        'server_started': True,
        'endpoints_available': ['/', '/features', '/predict', '/health', '/debug_status', '/model_info', '/test_fatal', '/test_minor']
    }
    
    print(f"🏥 Health check: {status}")
    return jsonify(response)

@app.route('/debug_status', methods=['GET'])
def debug_status():
    """Debug endpoint to check what's loaded"""
    status = {
        'flask_running': True,
        'model_loaded': model is not None,
        'meta_loaded': meta is not None,
        'model_is_pipeline': model_is_pipeline,
        'model_type': type(model).__name__ if model else 'None',
        'features_available': 'preprocessing_info' in meta if meta else False,
        'metadata_path': 'models/model_metadata.json',
        'model_path': 'models/car_crash_model.pkl',
        'files_exist': {
            'metadata': os.path.exists('models/model_metadata.json'),
            'model': os.path.exists('models/car_crash_model.pkl')
        },
        'working_directory': os.getcwd(),
        'python_version': os.sys.version,
        'timestamp': datetime.now().isoformat()
    }
    
    if meta and 'preprocessing_info' in meta:
        prep_info = meta['preprocessing_info']
        status['feature_counts'] = {
            'numeric': len(prep_info.get('numeric_features', [])),
            'categorical': len(prep_info.get('categorical_features', [])),
            'binary': len(prep_info.get('binary_features', []))
        }
        status['all_features_count'] = len(prep_info.get('all_features', []))
    
    if model_is_pipeline and model is not None:
        status['pipeline_steps'] = []
        for i, (name, step) in enumerate(model.steps, 1):
            status['pipeline_steps'].append({
                'step': i,
                'name': name,
                'type': type(step).__name__
            })
    
    return jsonify(status)

@app.route('/model_info', methods=['GET'])
def model_info():
    """Get detailed model information"""
    if model is None:
        return jsonify({
            'success': False, 
            'error': 'Model not loaded',
            'timestamp': datetime.now().isoformat()
        }), 503
    
    info = {
        'success': True,
        'model_type': type(model).__name__,
        'model_is_pipeline': model_is_pipeline,
        'model_info': meta.get('model_info', {}) if meta else {},
        'features': meta.get('preprocessing_info', {}) if meta else {},
        'metadata_loaded': meta is not None,
        'feature_counts': {
            'total': len(all_features),
            'numeric': len(numeric_features),
            'categorical': len(categorical_features),
            'binary': len(binary_features)
        }
    }
    
    if model_is_pipeline:
        info['pipeline_steps'] = []
        for i, (name, step) in enumerate(model.steps, 1):
            info['pipeline_steps'].append({
                'step': i,
                'name': name,
                'type': type(step).__name__
            })
    
    return jsonify(info)

@app.route('/static/<path:filename>')
def serve_static(filename):
    """Serve static files"""
    return send_from_directory(app.static_folder, filename)

@app.route('/favicon.ico')
def favicon():
    """Serve favicon"""
    return send_from_directory(app.static_folder, 'favicon.ico')

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({
        'success': False,
        'error': 'Endpoint not found',
        'path': request.path,
        'timestamp': datetime.now().isoformat(),
        'available_endpoints': ['/', '/features', '/predict', '/health', '/debug_status', '/model_info', '/test_fatal', '/test_minor']
    }), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    return jsonify({
        'success': False,
        'error': 'Internal server error',
        'timestamp': datetime.now().isoformat()
    }), 500

@app.before_request
def before_request():
    """Log incoming requests"""
    if request.path not in ['/static/', '/favicon.ico', '/health']:
        print(f"🌐 {request.method} {request.path} - {datetime.now().strftime('%H:%M:%S')}")

if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("🚗 CAR CRASH SEVERITY PREDICTOR")
    print("=" * 60)
    print(f"📅 Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📁 Working directory: {os.getcwd()}")
    print(f"📁 Static folder: {os.path.abspath(app.static_folder)}")
    print(f"📁 Template folder: {os.path.abspath(app.template_folder)}")
    print(f"🤖 Model loaded: {model is not None}")
    print(f"📄 Metadata loaded: {meta is not None}")
    print("=" * 60)
    print("🌐 Starting Flask server on http://localhost:5000")
    print("🔗 Available endpoints:")
    print("  /             - Main application")
    print("  /features     - Get form field configuration")
    print("  /predict      - Make predictions (POST)")
    print("  /health       - Health check")
    print("  /debug_status - Debug information")
    print("  /model_info   - Model details")
    print("  /test_fatal   - Test fatal prediction")
    print("  /test_minor   - Test minor injury prediction")
    print("=" * 60)
    print("🛑 Press Ctrl+C to stop the server")
    print("=" * 60 + "\n")
    
    # Run the app
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True,
        threaded=True
    )