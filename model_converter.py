"""
Model Converter Helper Script
This script helps convert and fix pickle compatibility issues with the kidney stone model
"""

import os
import sys

def convert_model():
    """Convert the model to a more compatible format"""
    
    print("=" * 60)
    print("Kidney Stone Model Converter")
    print("=" * 60)
    print()
    
    # Check for model file
    model_file = "kidney_stone_hybrid_model.pkl"
    if not os.path.exists(model_file):
        print(f"❌ Error: {model_file} not found in current directory")
        print(f"📁 Current directory: {os.getcwd()}")
        print("\nAvailable .pkl files:")
        pkl_files = [f for f in os.listdir('.') if f.endswith('.pkl')]
        if pkl_files:
            for f in pkl_files:
                print(f"  - {f}")
        else:
            print("  (none found)")
        return False
    
    print(f"✅ Found model file: {model_file}")
    print()
    
    # Try different loading methods
    model = None
    successful_method = None
    
    # Method 1: Try joblib
    print("🔄 Attempting to load with joblib...")
    try:
        import joblib
        model = joblib.load(model_file)
        successful_method = "joblib"
        print("✅ Successfully loaded with joblib!")
    except ImportError:
        print("⚠️  joblib not installed (pip install joblib)")
    except Exception as e:
        print(f"❌ Failed: {str(e)[:100]}")
    
    # Method 2: Try dill
    if model is None:
        print("\n🔄 Attempting to load with dill...")
        try:
            import dill
            with open(model_file, 'rb') as f:
                model = dill.load(f, encoding='latin1')
            successful_method = "dill"
            print("✅ Successfully loaded with dill!")
        except ImportError:
            print("⚠️  dill not installed (pip install dill)")
        except Exception as e:
            print(f"❌ Failed: {str(e)[:100]}")
    
    # Method 3: Try pickle with latin1
    if model is None:
        print("\n🔄 Attempting to load with pickle (latin1)...")
        try:
            import pickle
            with open(model_file, 'rb') as f:
                model = pickle.load(f, encoding='latin1')
            successful_method = "pickle_latin1"
            print("✅ Successfully loaded with pickle (latin1)!")
        except Exception as e:
            print(f"❌ Failed: {str(e)[:100]}")
    
    # Method 4: Try pickle with bytes
    if model is None:
        print("\n🔄 Attempting to load with pickle (bytes)...")
        try:
            import pickle
            with open(model_file, 'rb') as f:
                model = pickle.load(f, encoding='bytes')
            successful_method = "pickle_bytes"
            print("✅ Successfully loaded with pickle (bytes)!")
        except Exception as e:
            print(f"❌ Failed: {str(e)[:100]}")
    
    if model is None:
        print("\n" + "=" * 60)
        print("❌ FAILED: Could not load model with any method")
        print("=" * 60)
        print("\nPossible solutions:")
        print("1. The model was saved with a Python version incompatible with your current version")
        print("2. Try loading in the original Python environment where it was saved")
        print("3. Contact the person who created the model for the correct Python/library versions")
        print("4. Re-train the model in your current environment")
        return False
    
    print("\n" + "=" * 60)
    print(f"✅ SUCCESS: Model loaded using {successful_method}")
    print("=" * 60)
    
    # Inspect model structure
    print("\n📊 Model Structure:")
    print(f"  Type: {type(model).__name__}")
    
    if hasattr(model, '__dict__'):
        print(f"  Attributes: {list(model.__dict__.keys())}")
    
    # Check for expected components
    print("\n🔍 Checking model components:")
    
    components_found = []
    components_missing = []
    
    if hasattr(model, 'feature_extractor') or hasattr(model, 'cnn_model'):
        components_found.append("✅ CNN feature extractor found")
    else:
        components_missing.append("❌ CNN feature extractor not found")
    
    if hasattr(model, 'svm_classifier') or hasattr(model, 'classifier'):
        components_found.append("✅ SVM classifier found")
    else:
        components_missing.append("❌ SVM classifier not found")
    
    if hasattr(model, 'predict'):
        components_found.append("✅ predict() method available")
    else:
        components_missing.append("❌ predict() method not found")
    
    if hasattr(model, 'predict_proba'):
        components_found.append("✅ predict_proba() method available")
    else:
        components_missing.append("❌ predict_proba() method not found")
    
    for comp in components_found:
        print(f"  {comp}")
    for comp in components_missing:
        print(f"  {comp}")
    
    # Try to save in a more compatible format
    print("\n🔄 Saving model in compatible format...")
    
    output_file = "kidney_stone_hybrid_model_converted.pkl"
    
    try:
        # Try saving with joblib (most reliable)
        import joblib
        joblib.dump(model, output_file, compress=3)
        print(f"✅ Saved successfully as: {output_file}")
        print("   (using joblib compression)")
        
        # Also save with pickle protocol 4 for compatibility
        import pickle
        output_file_p4 = "kidney_stone_hybrid_model_protocol4.pkl"
        with open(output_file_p4, 'wb') as f:
            pickle.dump(model, f, protocol=4)
        print(f"✅ Also saved as: {output_file_p4}")
        print("   (using pickle protocol 4)")
        
    except Exception as e:
        print(f"❌ Error saving: {str(e)}")
        return False
    
    print("\n" + "=" * 60)
    print("✅ CONVERSION COMPLETE!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Rename the converted file:")
    print(f"   mv {output_file} kidney_stone_hybrid_model.pkl")
    print("2. Or update app.py to use the new filename")
    print("3. Run the Streamlit app again")
    
    return True

def check_environment():
    """Check the Python environment and installed packages"""
    print("\n📦 Environment Information:")
    print(f"  Python version: {sys.version}")
    print(f"  Python executable: {sys.executable}")
    print()
    
    packages = [
        'tensorflow',
        'scikit-learn',
        'sklearn',
        'numpy',
        'PIL',
        'joblib',
        'dill',
        'streamlit'
    ]
    
    print("📚 Package versions:")
    for package in packages:
        try:
            if package == 'PIL':
                import PIL
                print(f"  ✅ {package}: {PIL.__version__}")
            elif package == 'scikit-learn':
                import sklearn
                print(f"  ✅ {package}: {sklearn.__version__}")
            else:
                mod = __import__(package)
                version = getattr(mod, '__version__', 'unknown')
                print(f"  ✅ {package}: {version}")
        except ImportError:
            print(f"  ❌ {package}: not installed")
    print()

if __name__ == "__main__":
    print("🏥 Kidney Stone Model Converter")
    print()
    
    # Check environment
    check_environment()
    
    # Convert model
    success = convert_model()
    
    if success:
        print("\n✅ All done! You can now run your Streamlit app.")
    else:
        print("\n❌ Conversion failed. Please check the error messages above.")
        print("\nFor additional help, try:")
        print("  pip install --upgrade joblib dill tensorflow scikit-learn")