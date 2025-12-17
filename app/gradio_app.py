"""
Gradio web interface for clickbait headline detection.
Professional, clean UI without emojis.
"""

import os
import sys
import gradio as gr
import pandas as pd
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.utils import load_config, set_seed
from src.baseline_model import BaselineClickbaitDetector
from src.neural_model import NeuralClickbaitDetector
from src.feature_extraction import StylisticFeatureExtractor


# Custom CSS for professional styling
CUSTOM_CSS = """
    .gradio-container {
        font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
    }
"""


class ClickbaitDetectorApp:
    """Gradio application for clickbait detection."""

    def __init__(self, config_path="config.yaml"):
        # Change to project root directory
        self.project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        os.chdir(self.project_root)
        
        # Load configuration
        self.config = load_config(config_path)
        set_seed(self.config['random_seed'])

        # Initialize feature extractor
        self.feature_extractor = StylisticFeatureExtractor(self.config)

        # Initialize models
        self.baseline_model = None
        self.distilbert_model = None
        self.roberta_model = None
        self.twitter_roberta_model = None
        
        self.model_metrics = {}
        self._load_models()
        self._load_metrics()

    def _load_models(self):
        """Load all trained models."""
        try:
            # Load Baseline model
            baseline_path = os.path.join(self.config['paths']['models_dir'], 'baseline_lr.pkl')
            if os.path.exists(baseline_path):
                self.baseline_model = BaselineClickbaitDetector(self.config)
                self.baseline_model.load(baseline_path)
                print("[OK] Baseline model loaded")

            # Load DistilBERT model
            distilbert_path = os.path.join(self.config['paths']['models_dir'], 'distilbert_50pct_model')
            if os.path.exists(distilbert_path):
                self.distilbert_model = NeuralClickbaitDetector(self.config)
                self.distilbert_model.load(distilbert_path)
                print("[OK] DistilBERT model loaded")

            # Load RoBERTa model
            roberta_path = os.path.join(self.config['paths']['models_dir'], 'roberta_model')
            if os.path.exists(roberta_path):
                roberta_config = self.config.copy()
                roberta_config['neural'] = self.config['neural'].copy()
                roberta_config['neural']['model_name'] = 'roberta-base'
                self.roberta_model = NeuralClickbaitDetector(roberta_config)
                self.roberta_model.load(roberta_path)
                print("[OK] RoBERTa model loaded")

            # Load Twitter-RoBERTa model
            twitter_path = os.path.join(self.config['paths']['models_dir'], 'twitter_roberta_model')
            if os.path.exists(twitter_path):
                twitter_config = self.config.copy()
                twitter_config['neural'] = self.config['neural'].copy()
                twitter_config['neural']['model_name'] = 'cardiffnlp/twitter-roberta-base'
                self.twitter_roberta_model = NeuralClickbaitDetector(twitter_config)
                self.twitter_roberta_model.load(twitter_path)
                print("[OK] Twitter-RoBERTa model loaded")

        except Exception as e:
            print(f"Error loading models: {e}")

    def _load_metrics(self):
        """Load model metrics."""
        self.model_metrics = {
            'Baseline': {
                'accuracy': 0.7818, 'precision': 0.5161, 'recall': 0.7204,
                'f1': 0.6014, 'roc_auc': 0.8343
            },
            'DistilBERT': {
                'accuracy': 0.8457, 'precision': 0.6901, 'recall': 0.5892,
                'f1': 0.6357, 'roc_auc': 0.8642
            },
            'RoBERTa': {
                'accuracy': 0.8498, 'precision': 0.6756, 'recall': 0.6589,
                'f1': 0.6672, 'roc_auc': 0.8896
            },
            'Twitter-RoBERTa': {
                'accuracy': 0.8142, 'precision': 0.5636, 'recall': 0.8276,
                'f1': 0.6705, 'roc_auc': 0.8988
            }
        }
        print("[OK] Model metrics loaded")

    def predict_single(self, headline: str, model_choice: str) -> tuple:
        """Predict clickbait for a single headline."""
        if not headline or headline.strip() == "":
            return "Please enter a headline", "", ""

        headline = headline.strip()
        results = {}

        # Baseline prediction
        if model_choice in ["Baseline", "All Models"] and self.baseline_model is not None:
            features = self.feature_extractor.extract_features_batch([headline])
            pred = self.baseline_model.predict(features)[0]
            proba = self.baseline_model.predict_proba(features)[0]
            results['baseline'] = {
                'prediction': 'Clickbait' if pred == 1 else 'Legitimate',
                'confidence': float(proba[1]) if pred == 1 else float(proba[0]),
                'clickbait_prob': float(proba[1]),
                'legitimate_prob': float(proba[0])
            }

        # DistilBERT prediction
        if model_choice in ["DistilBERT", "All Models"] and self.distilbert_model is not None:
            pred = self.distilbert_model.predict(np.array([headline]))[0]
            proba = self.distilbert_model.predict_proba(np.array([headline]))[0]
            results['distilbert'] = {
                'prediction': 'Clickbait' if pred == 1 else 'Legitimate',
                'confidence': float(proba[1]) if pred == 1 else float(proba[0]),
                'clickbait_prob': float(proba[1]),
                'legitimate_prob': float(proba[0])
            }

        # RoBERTa prediction
        if model_choice in ["RoBERTa", "All Models"] and self.roberta_model is not None:
            pred = self.roberta_model.predict(np.array([headline]))[0]
            proba = self.roberta_model.predict_proba(np.array([headline]))[0]
            results['roberta'] = {
                'prediction': 'Clickbait' if pred == 1 else 'Legitimate',
                'confidence': float(proba[1]) if pred == 1 else float(proba[0]),
                'clickbait_prob': float(proba[1]),
                'legitimate_prob': float(proba[0])
            }

        # Twitter-RoBERTa prediction
        if model_choice in ["Twitter-RoBERTa", "All Models"] and self.twitter_roberta_model is not None:
            pred = self.twitter_roberta_model.predict(np.array([headline]))[0]
            proba = self.twitter_roberta_model.predict_proba(np.array([headline]))[0]
            results['twitter_roberta'] = {
                'prediction': 'Clickbait' if pred == 1 else 'Legitimate',
                'confidence': float(proba[1]) if pred == 1 else float(proba[0]),
                'clickbait_prob': float(proba[1]),
                'legitimate_prob': float(proba[0])
            }

        if len(results) == 0:
            return "No models available", "", ""

        # Model display names
        model_names = {
            'baseline': 'Baseline (LR)',
            'distilbert': 'DistilBERT',
            'roberta': 'RoBERTa',
            'twitter_roberta': 'Twitter-RoBERTa'
        }

        # Create prediction text
        prediction_lines = []
        for model_key, result in results.items():
            model_display = model_names.get(model_key, model_key)
            status = "CLICKBAIT" if result['prediction'] == 'Clickbait' else "LEGITIMATE"
            prediction_lines.append(
                f"**{model_display}**: {status} ({result['confidence']*100:.1f}% confidence)"
            )
        prediction_text = "\n\n".join(prediction_lines)

        # Create confidence breakdown
        confidence_text = "### Probability Breakdown\n\n"
        for model_key, result in results.items():
            model_display = model_names.get(model_key, model_key)
            confidence_text += f"**{model_display}**\n"
            confidence_text += f"- Clickbait: {result['clickbait_prob']*100:.2f}%\n"
            confidence_text += f"- Legitimate: {result['legitimate_prob']*100:.2f}%\n\n"

        # Feature analysis for baseline
        details_html = ""
        if 'baseline' in results:
            features = self.feature_extractor.extract_all_features(headline)
            details_html = """
            <div style='padding: 20px; background: #f8f9fa; border-radius: 8px; 
                        border-left: 4px solid #1e3a5f; margin-top: 15px;'>
                <h4 style='margin-top: 0; color: #1e3a5f; font-weight: 600;'>Stylistic Feature Analysis</h4>
                <table style='width: 100%; border-collapse: collapse; font-size: 14px;'>
            """
            feature_rows = []
            if features['exclamation_count'] > 0:
                feature_rows.append(f"<tr><td style='padding: 8px 0; border-bottom: 1px solid #dee2e6;'>Exclamation marks</td><td style='text-align: right; padding: 8px 0; border-bottom: 1px solid #dee2e6; font-weight: 600;'>{features['exclamation_count']}</td></tr>")
            if features['has_question_word']:
                feature_rows.append("<tr><td style='padding: 8px 0; border-bottom: 1px solid #dee2e6;'>Contains question words</td><td style='text-align: right; padding: 8px 0; border-bottom: 1px solid #dee2e6; font-weight: 600;'>Yes</td></tr>")
            if features['has_clickbait_keyword']:
                feature_rows.append(f"<tr><td style='padding: 8px 0; border-bottom: 1px solid #dee2e6;'>Clickbait keywords</td><td style='text-align: right; padding: 8px 0; border-bottom: 1px solid #dee2e6; font-weight: 600;'>{features['clickbait_keyword_count']}</td></tr>")
            if features['has_personal_pronoun']:
                feature_rows.append("<tr><td style='padding: 8px 0; border-bottom: 1px solid #dee2e6;'>Personal pronouns</td><td style='text-align: right; padding: 8px 0; border-bottom: 1px solid #dee2e6; font-weight: 600;'>Detected</td></tr>")
            if features['leading_number'] > 0:
                feature_rows.append(f"<tr><td style='padding: 8px 0; border-bottom: 1px solid #dee2e6;'>Leading number</td><td style='text-align: right; padding: 8px 0; border-bottom: 1px solid #dee2e6; font-weight: 600;'>{features['leading_number']}</td></tr>")
            if features['emotional_word_count'] > 0:
                feature_rows.append(f"<tr><td style='padding: 8px 0; border-bottom: 1px solid #dee2e6;'>Emotional words</td><td style='text-align: right; padding: 8px 0; border-bottom: 1px solid #dee2e6; font-weight: 600;'>{features['emotional_word_count']}</td></tr>")
            feature_rows.append(f"<tr><td style='padding: 8px 0; border-bottom: 1px solid #dee2e6;'>Word count</td><td style='text-align: right; padding: 8px 0; border-bottom: 1px solid #dee2e6; font-weight: 600;'>{features['word_count']}</td></tr>")
            feature_rows.append(f"<tr><td style='padding: 8px 0;'>Character length</td><td style='text-align: right; padding: 8px 0; font-weight: 600;'>{features['char_length']}</td></tr>")
            details_html += "".join(feature_rows)
            details_html += "</table></div>"

        return prediction_text, confidence_text, details_html

    def predict_batch(self, file) -> pd.DataFrame:
        """Predict clickbait for a batch of headlines."""
        if file is None:
            return pd.DataFrame({"Error": ["Please upload a CSV file"]})
        try:
            df = pd.read_csv(file.name)
            if 'headline' not in df.columns:
                return pd.DataFrame({"Error": ["CSV must contain 'headline' column"]})
            headlines = df['headline'].values

            if self.baseline_model:
                features = self.feature_extractor.extract_features_batch(headlines)
                preds = self.baseline_model.predict(features)
                proba = self.baseline_model.predict_proba(features)[:, 1]
                df['baseline_pred'] = ['Clickbait' if p == 1 else 'Legitimate' for p in preds]
                df['baseline_conf'] = [f"{p*100:.1f}%" for p in proba]

            if self.distilbert_model:
                preds = self.distilbert_model.predict(headlines)
                proba = self.distilbert_model.predict_proba(headlines)[:, 1]
                df['distilbert_pred'] = ['Clickbait' if p == 1 else 'Legitimate' for p in preds]
                df['distilbert_conf'] = [f"{p*100:.1f}%" for p in proba]

            if self.roberta_model:
                preds = self.roberta_model.predict(headlines)
                proba = self.roberta_model.predict_proba(headlines)[:, 1]
                df['roberta_pred'] = ['Clickbait' if p == 1 else 'Legitimate' for p in preds]
                df['roberta_conf'] = [f"{p*100:.1f}%" for p in proba]

            if self.twitter_roberta_model:
                preds = self.twitter_roberta_model.predict(headlines)
                proba = self.twitter_roberta_model.predict_proba(headlines)[:, 1]
                df['twitter_roberta_pred'] = ['Clickbait' if p == 1 else 'Legitimate' for p in preds]
                df['twitter_roberta_conf'] = [f"{p*100:.1f}%" for p in proba]

            return df
        except Exception as e:
            return pd.DataFrame({"Error": [str(e)]})

    def get_metrics_html(self):
        """Generate HTML for model metrics comparison."""
        metrics_html = """
        <style>
            .metrics-container { 
                font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; 
                padding: 25px;
                max-width: 1200px;
                margin: 0 auto;
            }
            .metrics-title {
                text-align: center;
                font-size: 1.8em;
                font-weight: 700;
                color: #1e3a5f;
                margin-bottom: 30px;
                letter-spacing: -0.5px;
            }
            .metrics-grid { 
                display: grid; 
                grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); 
                gap: 20px; 
                margin-bottom: 30px; 
            }
            .model-card { 
                background: #ffffff;
                border-radius: 12px; 
                padding: 24px;
                box-shadow: 0 2px 12px rgba(0,0,0,0.08);
                border: 1px solid #e9ecef;
                transition: transform 0.2s, box-shadow 0.2s;
            }
            .model-card:hover {
                transform: translateY(-2px);
                box-shadow: 0 4px 20px rgba(0,0,0,0.12);
            }
            .model-card.baseline { border-top: 4px solid #f59e0b; }
            .model-card.distilbert { border-top: 4px solid #8b5cf6; }
            .model-card.roberta { border-top: 4px solid #ef4444; }
            .model-card.twitter { border-top: 4px solid #3b82f6; }
            .model-title { 
                font-size: 1.25em; 
                font-weight: 700; 
                color: #1e293b;
                margin-bottom: 4px; 
            }
            .model-subtitle { 
                font-size: 0.85em; 
                color: #64748b; 
                margin-bottom: 18px;
                font-weight: 500;
            }
            .metric-row { 
                display: flex; 
                justify-content: space-between; 
                align-items: center;
                padding: 10px 0; 
                border-bottom: 1px solid #f1f5f9; 
            }
            .metric-row:last-child { border-bottom: none; }
            .metric-label { 
                color: #64748b; 
                font-size: 0.9em;
                font-weight: 500;
            }
            .metric-value { 
                font-weight: 700;
                font-size: 1em;
                color: #1e293b;
            }
            .metric-value.high { color: #10b981; }
            .metric-value.medium { color: #f59e0b; }
            .best-badge { 
                background: #10b981; 
                color: white; 
                padding: 2px 8px; 
                border-radius: 12px; 
                font-size: 0.7em; 
                margin-left: 8px;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.5px;
            }
        </style>
        
        <div class="metrics-container">
            <div class="metrics-title">Model Performance Comparison</div>
            <div class="metrics-grid">
        """
        
        models = [
            ('Baseline', 'baseline', '50 stylistic features'),
            ('DistilBERT', 'distilbert', '66M parameters'),
            ('RoBERTa', 'roberta', '124M parameters'),
            ('Twitter-RoBERTa', 'twitter', '124M parameters')
        ]
        
        best = {'accuracy': 0.8498, 'precision': 0.6901, 'recall': 0.8276, 'f1': 0.6705, 'roc_auc': 0.8988}
        
        for name, css_class, desc in models:
            m = self.model_metrics.get(name, {})
            metrics_html += f'''
            <div class="model-card {css_class}">
                <div class="model-title">{name}</div>
                <div class="model-subtitle">{desc}</div>
                <div class="metric-row">
                    <span class="metric-label">Accuracy</span>
                    <span class="metric-value {'high' if m.get('accuracy',0) >= 0.84 else 'medium'}">{m.get('accuracy',0):.2%}{'<span class="best-badge">Best</span>' if m.get('accuracy',0) == best['accuracy'] else ''}</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">Precision</span>
                    <span class="metric-value {'high' if m.get('precision',0) >= 0.65 else 'medium'}">{m.get('precision',0):.2%}{'<span class="best-badge">Best</span>' if m.get('precision',0) == best['precision'] else ''}</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">Recall</span>
                    <span class="metric-value {'high' if m.get('recall',0) >= 0.7 else 'medium'}">{m.get('recall',0):.2%}{'<span class="best-badge">Best</span>' if m.get('recall',0) == best['recall'] else ''}</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">F1 Score</span>
                    <span class="metric-value {'high' if m.get('f1',0) >= 0.65 else 'medium'}">{m.get('f1',0):.2%}{'<span class="best-badge">Best</span>' if m.get('f1',0) == best['f1'] else ''}</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">ROC-AUC</span>
                    <span class="metric-value {'high' if m.get('roc_auc',0) >= 0.88 else 'medium'}">{m.get('roc_auc',0):.2%}{'<span class="best-badge">Best</span>' if m.get('roc_auc',0) == best['roc_auc'] else ''}</span>
                </div>
            </div>
            '''
        
        metrics_html += '''
            </div>
        </div>
        '''
        return metrics_html


def create_interface(config_path="config.yaml"):
    """Create Gradio interface."""
    app = ClickbaitDetectorApp(config_path)

    # Theme configuration
    theme = gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate",
        neutral_hue="slate",
        font=gr.themes.GoogleFont("Inter"),
    ).set(
        body_background_fill="#f8fafc",
        block_background_fill="#ffffff",
        block_border_width="1px",
        block_border_color="#e2e8f0",
        block_radius="12px",
        button_primary_background_fill="#1e3a5f",
        button_primary_background_fill_hover="#2d5a87",
    )

    with gr.Blocks(title="Clickbait Headline Detector", theme=theme, css=CUSTOM_CSS) as demo:
        
        # Header
        gr.Markdown("""
            # Clickbait Headline Detector
            **NLP system comparing 4 models trained on Clickbait Challenge 2017 dataset**
        """)

        with gr.Tabs():
            # Tab 1: Analyze Headline
            with gr.Tab("Analyze Headline"):
                gr.Markdown("### Enter a headline to analyze")
                with gr.Row():
                    with gr.Column(scale=2):
                        headline_input = gr.Textbox(
                            label="Headline",
                            placeholder="Type or paste a headline here...",
                            lines=2,
                            show_label=True
                        )
                        model_choice = gr.Radio(
                            choices=["All Models", "Baseline", "DistilBERT", "RoBERTa", "Twitter-RoBERTa"],
                            value="All Models",
                            label="Select Model",
                            interactive=True
                        )
                        predict_button = gr.Button("Analyze", variant="primary", size="lg")
                    
                    with gr.Column(scale=3):
                        prediction_output = gr.Markdown(label="Prediction Results")
                        confidence_output = gr.Markdown(label="Confidence Breakdown")
                
                features_output = gr.HTML(label="Feature Analysis")

                predict_button.click(
                    fn=app.predict_single,
                    inputs=[headline_input, model_choice],
                    outputs=[prediction_output, confidence_output, features_output]
                )

                gr.Markdown("### Example Headlines")
                gr.Examples(
                    examples=[
                        ["You Won't Believe What This Celebrity Did Next!", "All Models"],
                        ["Federal Reserve Announces Interest Rate Decision", "All Models"],
                        ["10 Shocking Facts That Will Change Your Life Forever", "All Models"],
                        ["Scientists Discover New Species in Amazon Rainforest", "All Models"],
                        ["This Simple Trick Will Save You Thousands", "All Models"],
                        ["Congress Passes Infrastructure Bill", "All Models"],
                    ],
                    inputs=[headline_input, model_choice],
                    label=""
                )

            # Tab 2: Model Metrics
            with gr.Tab("Model Metrics"):
                gr.HTML(app.get_metrics_html())



        # Footer
        gr.Markdown("""
            ---
            <div style='text-align: center; color: #64748b; font-size: 0.9em;'>
                MSML641 Natural Language Processing | Clickbait Headline Detector
            </div>
        """)

    return demo


if __name__ == "__main__":
    import argparse
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    default_config = os.path.join(project_root, "config.yaml")

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=default_config)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    demo = create_interface(args.config)
    demo.launch(share=args.share, server_port=args.port)
