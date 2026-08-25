"""
Web Application Server for TF-1 Transformer Text Classification Demo.
Serves a modern glassmorphic web UI with interactive flashcards and real-time inference.
"""

import os
import sys
import time
import json
import mimetypes
import warnings
import contextlib
import argparse
from http.server import HTTPServer, BaseHTTPRequestHandler

# Suppress Hugging Face background noise
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
warnings.filterwarnings("ignore")

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
sys.path.insert(0, CURRENT_DIR)
sys.path.insert(0, PROJECT_ROOT)

@contextlib.contextmanager
def suppress_stdout_stderr():
    with open(os.devnull, 'w') as devnull:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = devnull
        sys.stderr = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr


with suppress_stdout_stderr():
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, logging as hf_logging
    hf_logging.set_verbosity_error()

try:
    from dataset import AG_NEWS_LABELS, load_ag_news_data, clean_ag_news_text
    from models import TFIDFClassifier, get_transformer_classifier
except ImportError:
    from transformer_text_classification.app.dataset import AG_NEWS_LABELS, load_ag_news_data, clean_ag_news_text
    from transformer_text_classification.app.models import TFIDFClassifier, get_transformer_classifier

WEB_DIR = os.path.join(CURRENT_DIR, "web")
CHECKPOINT_PATH = os.path.join(CURRENT_DIR, "results", "lora_model_weights.pt")

# Standard AG News class names in index order
AG_NEWS_CLASSES = ["World", "Sports", "Business", "Sci/Tech"]

# Global model holders
TFIDF_MODEL = None
LORA_MODEL = None
TOKENIZER = None
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

FAVICON_SVG = b'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><text y=".9em" font-size="90">&#9889;</text></svg>'''


def initialize_models():
    """Initializes models once at server startup."""
    global TFIDF_MODEL, LORA_MODEL, TOKENIZER, DEVICE

    print("\n" + "="*75)
    print(" [*] Initializing TF-1 Web Demo Inference Engine...")
    print("="*75)

    # 1. Train TF-IDF baseline
    print("[1/2] Fitting reference TF-IDF classifier on AG News dataset...")
    TFIDF_MODEL = TFIDFClassifier(max_features=20000, ngram_range=(1, 2))
    train_texts, train_labels, _, _ = load_ag_news_data(max_samples_per_class=500)
    clean_train = [clean_ag_news_text(t) for t in train_texts]
    TFIDF_MODEL.fit(clean_train, train_labels)
    print("      -> TF-IDF Baseline initialized (20,000 features).")

    # 2. Setup DistilBERT + Custom LoRA
    print(f"[2/2] Loading DistilBERT + Custom LoRA adapters on device: {DEVICE}...")
    TOKENIZER = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    
    with suppress_stdout_stderr():
        LORA_MODEL = get_transformer_classifier(model_type="lora", num_classes=4, lora_r=8, lora_alpha=16.0)

    # Search candidate checkpoint paths
    checkpoint_candidates = [
        CHECKPOINT_PATH,
        os.path.join(CURRENT_DIR, "lora_model_weights.pt"),
        os.path.join(PROJECT_ROOT, "02_transformer_text_classification", "app", "results", "lora_model_weights.pt"),
        os.path.join(PROJECT_ROOT, "02_transformer_text_classification", "lora_model_weights.pt"),
    ]

    loaded = False
    for candidate in checkpoint_candidates:
        if os.path.exists(candidate):
            try:
                state_dict = torch.load(candidate, map_location=DEVICE)
                LORA_MODEL.load_state_dict(state_dict, strict=False)
                print(f"      -> Successfully loaded trained LoRA weights from '{candidate}'")
                loaded = True
                break
            except Exception as e:
                print(f"      -> Warning loading '{candidate}': {e}")

    if not loaded:
        print("      -> Note: Trained weights file not found, using base adapters.")

    LORA_MODEL = LORA_MODEL.to(DEVICE)
    LORA_MODEL.eval()

    print("="*75)
    print(" [✓] Inference Engine Ready!")
    print("="*75)


class WebAppRequestHandler(BaseHTTPRequestHandler):
    """Handles static web file delivery and REST API prediction calls."""

    def log_message(self, format, *args):
        # Suppress default noisy access logs to keep terminal pristine
        return

    def do_GET(self):
        req_path = self.path.split("?")[0]

        # Handle favicon request gracefully
        if req_path == "/favicon.ico":
            self.send_response(200)
            self.send_header("Content-Type", "image/svg+xml")
            self.send_header("Content-Length", str(len(FAVICON_SVG)))
            self.end_headers()
            self.wfile.write(FAVICON_SVG)
            return

        if req_path in ["", "/"]:
            file_path = os.path.join(WEB_DIR, "index.html")
        else:
            rel_path = req_path.lstrip("/")
            file_path = os.path.join(WEB_DIR, rel_path)

        if os.path.exists(file_path) and os.path.isfile(file_path):
            mime_type, _ = mimetypes.guess_type(file_path)
            self.send_response(200)
            self.send_header("Content-Type", mime_type or "text/plain")
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.end_headers()
            with open(file_path, "rb") as f:
                self.wfile.write(f.read())
        else:
            self.send_response(404)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"404 Not Found")

    def do_POST(self):
        if self.path == "/api/predict":
            content_length = int(self.headers.get("Content-Length", 0))
            post_data = self.rfile.read(content_length)

            try:
                payload = json.loads(post_data.decode("utf-8"))
                raw_text = payload.get("text", "").strip()

                if not raw_text:
                    self.send_json_response({"error": "Empty text provided"}, status=400)
                    return

                start_t = time.perf_counter()
                clean_text = clean_ag_news_text(raw_text)

                # 1. TF-IDF Inference
                pred_idx_tfidf = int(TFIDF_MODEL.predict([clean_text])[0])
                probs_tfidf = TFIDF_MODEL.predict_proba([clean_text])[0]
                conf_tfidf = float(probs_tfidf[pred_idx_tfidf] * 100.0)

                tfidf_probs_dict = {
                    AG_NEWS_CLASSES[idx]: float(probs_tfidf[idx]) for idx in range(len(AG_NEWS_CLASSES))
                }

                # 2. DistilBERT + LoRA Inference
                inputs = TOKENIZER(clean_text, return_tensors="pt", truncation=True, max_length=128).to(DEVICE)
                with torch.no_grad():
                    outputs = LORA_MODEL(**inputs)
                    logits = outputs.logits if hasattr(outputs, 'logits') else outputs
                    lora_probs_tensor = torch.softmax(logits, dim=-1).squeeze().cpu()
                    lora_probs = lora_probs_tensor.tolist()
                    pred_idx_lora = int(torch.argmax(logits, dim=-1).item())
                    conf_lora = float(lora_probs[pred_idx_lora] * 100.0)

                lora_probs_dict = {
                    AG_NEWS_CLASSES[idx]: float(lora_probs[idx]) for idx in range(len(AG_NEWS_CLASSES))
                }

                # 3. Extract subword tokens
                subword_tokens = TOKENIZER.tokenize(clean_text)
                display_tokens = ["[CLS]"] + subword_tokens[:64] + (["[SEP]"] if len(subword_tokens) < 64 else ["..."])

                elapsed_ms = round((time.perf_counter() - start_t) * 1000, 1)

                pred_label_lora = AG_NEWS_CLASSES[pred_idx_lora]
                pred_label_tfidf = AG_NEWS_CLASSES[pred_idx_tfidf]
                short_display = raw_text if len(raw_text) <= 45 else raw_text[:42] + "..."

                # Clean, informative terminal logging
                print(f" [API Prediction] \"{short_display}\" ➔ LoRA: [{pred_label_lora}] ({conf_lora:.1f}%) | Latency: {elapsed_ms}ms")

                response_payload = {
                    "text": raw_text,
                    "cleaned_text": clean_text,
                    "lora": {
                        "predicted_label": pred_label_lora,
                        "predicted_index": pred_idx_lora,
                        "confidence": conf_lora,
                        "probabilities": lora_probs_dict
                    },
                    "tfidf": {
                        "predicted_label": pred_label_tfidf,
                        "predicted_index": pred_idx_tfidf,
                        "confidence": conf_tfidf,
                        "probabilities": tfidf_probs_dict
                    },
                    "tokens": display_tokens,
                    "latency_ms": elapsed_ms
                }

                self.send_json_response(response_payload)

            except Exception as e:
                self.send_json_response({"error": str(e)}, status=500)
        else:
            self.send_response(404)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"404 API Endpoint Not Found")

    def send_json_response(self, data, status=200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)


def start_server(host="127.0.0.1", port=7860):
    initialize_models()
    
    server_address = (host, port)
    httpd = None
    for test_port in range(port, port + 20):
        try:
            httpd = HTTPServer((host, test_port), WebAppRequestHandler)
            port = test_port
            break
        except OSError:
            continue

    if httpd is None:
        raise RuntimeError(f"Could not bind to any port in range {port}-{port+20}")

    url = f"http://{host}:{port}"
    print(f"\n🚀 TF-1 Interactive Web App is LIVE and accessible at:")
    print(f"👉 Local URL:   {url}")
    print(f"👉 Network URL: http://localhost:{port}\n")
    print("💡 Tip: Click any flashcard in the web UI or type custom text.")
    print("Press Ctrl+C in terminal to stop the server.\n")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[*] Shutting down web app server...")
        httpd.server_close()
        print("[✓] Server stopped gracefully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TF-1 Interactive Web App Server")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host address")
    parser.add_argument("--port", type=int, default=7860, help="Port number")
    args = parser.parse_args()

    start_server(host=args.host, port=args.port)
