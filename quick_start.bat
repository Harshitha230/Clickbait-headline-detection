@echo off
REM Quick Start Script for Clickbait Detector (Windows)
REM This script sets up the environment and runs the complete pipeline

echo ================================================
echo Clickbait Headline Detector - Quick Start
echo MSML641 NLP Final Project
echo ================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed. Please install Python 3.8 or higher.
    pause
    exit /b 1
)

echo [INFO] Python found
python --version

REM Check if virtual environment exists
if not exist "venv\" (
    echo [INFO] Creating virtual environment...
    python -m venv venv
) else (
    echo [INFO] Virtual environment already exists.
)

REM Activate virtual environment
echo [INFO] Activating virtual environment...
call venv\Scripts\activate.bat

REM Install dependencies
echo [INFO] Installing dependencies...
python -m pip install --upgrade pip
pip install -r requirements.txt

REM Download NLTK data
echo [INFO] Downloading NLTK data...
python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('averaged_perceptron_tagger', quiet=True); nltk.download('stopwords', quiet=True)"

REM Create necessary directories
echo [INFO] Creating project directories...
if not exist "data\raw" mkdir data\raw
if not exist "data\processed" mkdir data\processed
if not exist "models" mkdir models
if not exist "results\figures" mkdir results\figures
if not exist "results\metrics" mkdir results\metrics
if not exist "results\error_analysis" mkdir results\error_analysis
if not exist "tests" mkdir tests

REM Check if dataset exists
if not exist "data\raw\clickbait17-train-170331" (
    echo.
    echo [WARNING] Clickbait Challenge 2017 dataset not found!
    echo.
    echo Please download the dataset from:
    echo   https://webis.de/data/webis-clickbait-17.html
    echo.
    echo Extract and place these folders in data\raw\:
    echo   - clickbait17-train-170331\
    echo   - clickbait17-validation-170630\
    echo   - clickbait17-test-170720\
    echo.
    pause
)

echo.
echo ================================================
echo What would you like to do?
echo ================================================
echo 1) Run complete pipeline (data prep + training + evaluation)
echo 2) Train baseline model only
echo 3) Train neural model only
echo 4) Launch interactive interface (requires trained models)
echo 5) Run tests
echo 6) Generate visualizations
echo 7) Exit
echo.

set /p choice="Enter your choice (1-7): "

if "%choice%"=="1" (
    echo [INFO] Running complete pipeline...
    python train_models.py --all
    echo [INFO] Pipeline complete! Results saved to results/
    echo.
    echo [INFO] To launch the interface, run: python app/gradio_app.py
)

if "%choice%"=="2" (
    echo [INFO] Training baseline model...
    python train_models.py --prepare-data --extract-features --train-baseline
    echo [INFO] Baseline model trained! Saved to models/baseline_lr.pkl
)

if "%choice%"=="3" (
    echo [INFO] Training neural model...
    echo [WARNING] This may take a while. GPU recommended.
    python train_models.py --prepare-data --train-neural
    echo [INFO] Neural model trained!
)

if "%choice%"=="4" (
    echo [INFO] Launching interactive interface...
    if not exist "models\baseline_lr.pkl" (
        if not exist "models\roberta_model" (
            echo [ERROR] No trained models found. Please train models first (option 1, 2, or 3).
            pause
            exit /b 1
        )
    )
    python app/gradio_app.py
)

if "%choice%"=="5" (
    echo [INFO] Running tests...
    python -m pytest tests/ -v
)

if "%choice%"=="6" (
    echo [INFO] Generating visualizations...
    python analysis.py
    echo [INFO] Visualizations saved to results/figures/
)

if "%choice%"=="7" (
    echo [INFO] Exiting...
    exit /b 0
)

echo.
echo ================================================
echo Quick Start Complete!
echo ================================================
echo.
echo Next steps:
echo - View results in results/ directory
echo - Launch interface: python app/gradio_app.py
echo - Read documentation in README.md
echo - Review ethical considerations in ETHICAL_CONSIDERATIONS.md
echo.
echo To deactivate virtual environment, run: deactivate
echo.

pause
