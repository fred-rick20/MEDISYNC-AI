# MediSync AI

An educational Flask web application for preliminary cancer-risk screening estimates and general health information chat.

## What It Is

MediSync AI is an educational web application with two machine-learning screening estimate forms (for breast cancer and lung cancer) and a general health information chat. It is built for learning and demonstration — it is **not a medical device** and its outputs are **not a medical diagnosis**.

## Medical Disclaimer

All risk estimates and chat replies produced by MediSync AI are for educational and informational purposes only. They do not diagnose, treat, cure, or prevent any medical condition and do not replace advice from a qualified healthcare professional.

## Features

- **Breast cancer risk check**: 30-field numeric cell-nucleus measurement form with six selectable classical classifiers and inline validation.
- **Lung cancer risk check**: 15-field demographic, lifestyle, and symptom survey form evaluated locally by a logistic regression model.
- **Health information chat**: Plain-language Q&A assistant backed by a third-party language model, with per-user chat history and a clear-chat action.
- **User accounts and saved history**: Sign-up, login, profile overview, and a table of recent saved checks stored in a local SQLite database.
- **Contact and feedback forms**: Authenticated contact form (`/contact`) and footer feedback dialog (`/feedback`) persisted to the application database.
- **Public informational pages and styled error pages**: Public Home, Features, About, How it works (`/solutions`), The models (`/research`), and Blog pages, light and dark themes, and styled 404 and 500 pages.

## Models

- **Breast cancer (`Model/breast_cancer/model.py`)**: Six selectable scikit-learn classifiers — SVM (RBF kernel), SVM (linear kernel), K-nearest neighbours, Decision tree, Random forest, and Logistic regression — trained on 30 numeric cell-nucleus measurements by `Model/breast_cancer/Breast_cancer_prediction_final.py`.
- **Lung cancer (`Model/lung_cancer/predict_clean.py`)**: A scikit-learn logistic regression classifier (`logistic_model_clean.pkl`) on 15 survey inputs, trained by `Model/lung_cancer/train_clean.py`.
- **Health information chat (`chatbot.py`)**: A hosted third-party language model (default `meta-llama/Llama-3.1-8B-Instruct`, configurable via `HF_MODEL`) reached through the Hugging Face Inference Providers router with a health-assistant system prompt. This model is not trained by the project.

## Datasets

- **Breast cancer**: Wisconsin Breast Cancer Dataset (`Model/breast_cancer/breast-cancer-wisconsin-data.csv`).
- **Lung cancer**: Survey Lung Cancer Dataset (`Model/lung_cancer/surveylungcancer.csv`).

Original source links and dataset licences are not recorded in this repository.

## How to Run

Tested with Python 3.11.

1. Create and activate a virtual environment:

   ```bash
   python -m venv venv
   # Windows (PowerShell):
   .\venv\Scripts\Activate.ps1
   # macOS / Linux:
   source venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Create a `.env` file in the repository root (you can copy `.env.example`) and configure any environment variables you need:

   ```env
   HF_API_KEY=your_huggingface_token_here
   HF_MODEL=
   SECRET_KEY=
   FLASK_DEBUG=
   HOST=
   SESSION_COOKIE_SECURE=
   ```

   - Live chat replies require a valid `HF_API_KEY` with Inference Providers permission and available credits. Without a key or credits, the rest of the application still runs and the chat returns a fallback notice.
   - Set `SECRET_KEY` to a long random value for any real deployment so sessions persist across restarts.
   - Debug mode is off by default. Set `FLASK_DEBUG=1` (or `true`) only for local development.
   - Set `HOST` only if you need to bind to an address other than `127.0.0.1`, and set `SESSION_COOKIE_SECURE=true` when serving behind HTTPS.

4. Start the Flask application:

   ```bash
   python app.py
   ```

   On startup, `init_db()` creates the local SQLite database (`users.db`) automatically. By default the server binds to `127.0.0.1` on port `5000` with debug mode off; open `http://127.0.0.1:5000` in your browser.

   - **Public routes**: `/`, `/features`, `/about`, `/solutions`, `/research`, `/blog`, `/login`, `/signup`.
   - **Account-required routes**: `/ai-diagnosis`, `/lung-cancer-prediction`, `/breast-cancer-prediction`, `/chat`, `/profile`, `/contact`, and the form/API POST endpoints (`/predict_lung_cancer`, `/predict_breast_cancer`, `/api/chat`, `/api/chat/clear`, `/feedback`).

## How to Run the Tests

The test suite uses isolated temporary SQLite databases and makes no network requests:

```bash
python -m unittest discover -s tests -v
```

## Project Structure

```text
.
├── app.py                     # Flask routes, auth, SQLite init, error handlers
├── chatbot.py                 # Hugging Face router client and fallback handling
├── requirements.txt           # Python dependencies
├── .env.example               # Example environment variable names
├── DESIGN.md                  # UI design system and token reference
├── MEDISYNC-AI-main/          # Jinja templates, style.css, theme.js, static assets
├── Model/
│   ├── breast_cancer/         # Breast cancer training script, model files, dataset
│   └── lung_cancer/           # Lung cancer training script, clean model files, dataset
└── tests/                     # Unit tests (chatbot, encoding, endpoints, auth, routes)
```

## Limitations

- **Educational use only**: Results are model estimates and not a medical diagnosis.
- **Small datasets and no published evaluation**: Both models are trained on small tabular datasets and no formal evaluation results are published here.
- **Partial hosting hardening**: Debug mode is off by default and `POST /login` includes an in-memory rate limiter (5 failed attempts per 15 minutes per IP and email, per process, resetting on restart), but there are still no CSRF tokens yet and `SECRET_KEY` must be configured via the environment for persistent sessions.

## Team

- **Chukwugbo Angela Ifeyinwa** — Project Manager
- **Onwuharonye Fredrick** — Assistant CTO, UI design, frontend, backend and AI integration
- **Mbaeyi Chibuikem** — CTO, machine learning (model training and data)
