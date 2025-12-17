#!/bin/bash

# Quick Start Script for Clickbait Detector
# This script sets up the environment and runs the complete pipeline

set -e  # Exit on error

echo "================================================"
echo "Clickbait Headline Detector - Quick Start"
echo "MSML641 NLP Final Project"
echo "================================================"

# Color codes
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    print_error "Python 3 is not installed. Please install Python 3.8 or higher."
    exit 1
fi

print_status "Python 3 found: $(python3 --version)"

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    print_status "Creating virtual environment..."
    python3 -m venv venv
else
    print_status "Virtual environment already exists."
fi

# Activate virtual environment
print_status "Activating virtual environment..."
source venv/bin/activate || source venv/Scripts/activate

# Install dependencies
print_status "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Download NLTK data
print_status "Downloading NLTK data..."
python3 -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('averaged_perceptron_tagger', quiet=True); nltk.download('stopwords', quiet=True)"

# Create necessary directories
print_status "Creating project directories..."
mkdir -p data/{raw,processed}
mkdir -p models
mkdir -p results/{figures,metrics,error_analysis}
mkdir -p tests

# Check if dataset exists
if [ ! -d "data/raw/clickbait17-train-170331" ]; then
    print_warning "Clickbait Challenge 2017 dataset not found!"
    echo ""
    echo "Please download the dataset from:"
    echo "  https://webis.de/data/webis-clickbait-17.html"
    echo ""
    echo "Extract and place these folders in data/raw/:"
    echo "  - clickbait17-train-170331/"
    echo "  - clickbait17-validation-170630/"
    echo "  - clickbait17-test-170720/"
    echo ""
    read -p "Press Enter to continue (or Ctrl+C to exit and download data first)..."
fi

# Ask user what to do
echo ""
echo "================================================"
echo "What would you like to do?"
echo "================================================"
echo "1) Run complete pipeline (data prep + training + evaluation)"
echo "2) Train baseline model only"
echo "3) Train neural model only"
echo "4) Launch interactive interface (requires trained models)"
echo "5) Run tests"
echo "6) Generate visualizations"
echo "7) Exit"
echo ""
read -p "Enter your choice (1-7): " choice

case $choice in
    1)
        print_status "Running complete pipeline..."
        python3 train_models.py --all
        print_status "Pipeline complete! Results saved to results/"
        echo ""
        print_status "To launch the interface, run: python3 app/gradio_app.py"
        ;;
    2)
        print_status "Training baseline model..."
        python3 train_models.py --prepare-data --extract-features --train-baseline
        print_status "Baseline model trained! Saved to models/baseline_lr.pkl"
        ;;
    3)
        print_status "Training neural model..."
        print_warning "This may take a while. GPU recommended."
        python3 train_models.py --prepare-data --train-neural
        print_status "Neural model trained!"
        ;;
    4)
        print_status "Launching interactive interface..."
        if [ ! -f "models/baseline_lr.pkl" ] && [ ! -d "models/roberta_model" ]; then
            print_error "No trained models found. Please train models first (option 1, 2, or 3)."
            exit 1
        fi
        python3 app/gradio_app.py
        ;;
    5)
        print_status "Running tests..."
        python3 -m pytest tests/ -v
        ;;
    6)
        print_status "Generating visualizations..."
        python3 analysis.py
        print_status "Visualizations saved to results/figures/"
        ;;
    7)
        print_status "Exiting..."
        exit 0
        ;;
    *)
        print_error "Invalid choice. Exiting."
        exit 1
        ;;
esac

echo ""
echo "================================================"
echo "Quick Start Complete!"
echo "================================================"
echo ""
echo "Next steps:"
echo "- View results in results/ directory"
echo "- Launch interface: python3 app/gradio_app.py"
echo "- Read documentation in README.md"
echo "- Review ethical considerations in ETHICAL_CONSIDERATIONS.md"
echo ""
echo "To deactivate virtual environment, run: deactivate"
echo ""
