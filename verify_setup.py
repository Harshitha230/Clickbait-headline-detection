"""
Verification script to check if the project is set up correctly.
Run this after installation to verify everything works.
"""

import sys
import os

def print_header(text):
    """Print formatted header."""
    print("\n" + "="*60)
    print(f"  {text}")
    print("="*60)


def check_python_version():
    """Check Python version."""
    print("\n[1/8] Checking Python version...")
    version = sys.version_info
    if version.major >= 3 and version.minor >= 8:
        print(f"Python {version.major}.{version.minor}.{version.micro} (OK)")
        return True
    else:
        print(f"Python {version.major}.{version.minor}.{version.micro} (Need 3.8+)")
        return False


def check_dependencies():
    """Check if required packages are installed."""
    print("\n[2/8] Checking dependencies...")
    required_packages = [
        'numpy', 'pandas', 'sklearn', 'torch', 'transformers',
        'nltk', 'matplotlib', 'seaborn', 'gradio', 'yaml'
    ]

    all_installed = True
    for package in required_packages:
        try:
            if package == 'yaml':
                __import__('yaml')
            elif package == 'sklearn':
                __import__('sklearn')
            else:
                __import__(package)
            print(f"{package}")
        except ImportError:
            print(f"{package} (NOT INSTALLED)")
            all_installed = False

    return all_installed


def check_nltk_data():
    """Check if NLTK data is downloaded."""
    print("\n[3/8] Checking NLTK data...")
    try:
        import nltk

        required_data = ['punkt', 'averaged_perceptron_tagger', 'stopwords']
        all_present = True

        for data in required_data:
            try:
                if data == 'punkt':
                    nltk.data.find('tokenizers/punkt')
                elif data == 'averaged_perceptron_tagger':
                    nltk.data.find('taggers/averaged_perceptron_tagger')
                elif data == 'stopwords':
                    nltk.data.find('corpora/stopwords')
                print(f"{data}")
            except LookupError:
                print(f"{data} (NOT DOWNLOADED)")
                all_present = False

        return all_present
    except ImportError:
        print("NLTK not installed")
        return False


def check_directory_structure():
    """Check if project directories exist."""
    print("\n[4/8] Checking directory structure...")
    required_dirs = [
        'data/raw',
        'data/processed',
        'src',
        'models',
        'results/figures',
        'results/metrics',
        'results/error_analysis',
        'app',
        'tests'
    ]

    all_exist = True
    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            print(f"{dir_path}")
        else:
            print(f"{dir_path} (MISSING)")
            all_exist = False

    # Check for Clickbait Challenge 2017 dataset
    print("\n[4b/8] Checking for Clickbait Challenge 2017 dataset...")
    dataset_folders = [
        'data/raw/clickbait17-train-170331',
        'data/raw/clickbait17-validation-170630',
        'data/raw/clickbait17-test-170720'
    ]
    
    dataset_found = True
    for folder in dataset_folders:
        if os.path.exists(folder):
            print(f"{folder}")
        else:
            print(f"{folder} (NOT FOUND)")
            dataset_found = False
    
    if not dataset_found:
        print("\n⚠️  Dataset not found! Download from:")
        print("   https://webis.de/data/webis-clickbait-17.html")
        print("   Extract folders to data/raw/")

    return all_exist


def check_source_files():
    """Check if source files exist."""
    print("\n[5/8] Checking source files...")
    required_files = [
        'src/__init__.py',
        'src/utils.py',
        'src/data_preprocessing.py',
        'src/feature_extraction.py',
        'src/baseline_model.py',
        'src/neural_model.py',
        'src/evaluation.py',
        'train_models.py',
        'app/gradio_app.py',
        'config.yaml',
        'requirements.txt'
    ]

    all_exist = True
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"{file_path}")
        else:
            print(f"{file_path} (MISSING)")
            all_exist = False

    return all_exist


def check_config():
    """Check if config file is valid."""
    print("\n[6/8] Checking configuration...")
    try:
        import yaml
        with open('config.yaml', 'r') as f:
            config = yaml.safe_load(f)

        required_keys = ['random_seed', 'data', 'features', 'baseline', 'neural', 'paths']
        all_present = True

        for key in required_keys:
            if key in config:
                print(f"{key}")
            else:
                print(f"{key} (MISSING)")
                all_present = False

        return all_present
    except Exception as e:
        print(f"Error loading config: {e}")
        return False


def test_imports():
    """Test if key modules can be imported."""
    print("\n[7/8] Testing module imports...")
    try:
        # Add project root to path so 'src' is a package
        project_root = os.path.dirname(os.path.abspath(__file__))
        if project_root not in sys.path:
            sys.path.insert(0, project_root)

        from src.utils import load_config, set_seed
        print("utils")

        from src.data_preprocessing import DataPreprocessor
        print("data_preprocessing")

        from src.feature_extraction import StylisticFeatureExtractor
        print("feature_extraction")

        from src.baseline_model import BaselineClickbaitDetector
        print("baseline_model")

        from src.neural_model import NeuralClickbaitDetector
        print("neural_model")

        from src.evaluation import ModelEvaluator
        print("evaluation")

        return True
    except Exception as e:
        print(f"Import error: {e}")
        return False


def test_basic_functionality():
    """Test basic functionality."""
    print("\n[8/8] Testing basic functionality...")
    try:
        # Add project root to path so 'src' is a package
        project_root = os.path.dirname(os.path.abspath(__file__))
        if project_root not in sys.path:
            sys.path.insert(0, project_root)

        from src.utils import load_config, set_seed
        from src.feature_extraction import StylisticFeatureExtractor

        # Load config
        config = load_config('config.yaml')
        set_seed(42)
        print("Config loaded and seed set")

        # Test feature extraction
        extractor = StylisticFeatureExtractor(config)
        test_headline = "This is a test headline!"
        features = extractor.extract_all_features(test_headline)

        if len(features) > 0:
            print(f"Feature extraction works ({len(features)} features)")
        else:
            print("Feature extraction returned no features")
            return False

        return True
    except Exception as e:
        print(f"Functionality test failed: {e}")
        return False


def main():
    """Run all verification checks."""
    print_header("Clickbait Detector - Setup Verification")
    print("\nThis script checks if the project is set up correctly.")

    checks = [
        ("Python Version", check_python_version),
        ("Dependencies", check_dependencies),
        ("NLTK Data", check_nltk_data),
        ("Directory Structure", check_directory_structure),
        ("Source Files", check_source_files),
        ("Configuration", check_config),
        ("Module Imports", test_imports),
        ("Basic Functionality", test_basic_functionality)
    ]

    results = []
    for name, check_func in checks:
        try:
            result = check_func()
            results.append((name, result))
        except Exception as e:
            print(f"\nError in {name}: {e}")
            results.append((name, False))

    # Summary
    print_header("Verification Summary")
    passed = sum(1 for _, result in results if result)
    total = len(results)

    print(f"\nPassed: {passed}/{total} checks")
    print("\nDetailed Results:")
    for name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"  {status} - {name}")

    if passed == total:
        print("\n" + "="*60)
        print("  All checks passed! You're ready to go.")
        print("="*60)
        print("\nNext steps:")
        print("  1. Run: python train_models.py --all")
        print("  2. Or use: ./quick_start.sh (Linux/Mac) or quick_start.bat (Windows)")
        print("  3. Launch interface: python app/gradio_app.py")
        print("="*60)
        return 0
    else:
        print("\n" + "="*60)
        print("  Some checks failed. Please fix the issues above.")
        print("="*60)
        print("\nTroubleshooting:")
        print("  - Install missing packages: pip install -r requirements.txt")
        print("  - Download NLTK data: python -c 'import nltk; nltk.download(\"all\")'")
        print("  - Check that you're in the project root directory")
        print("="*60)
        return 1


if __name__ == "__main__":
    sys.exit(main())
