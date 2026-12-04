from flask import Flask, request, jsonify, render_template, send_from_directory, redirect, url_for, session, flash
import numpy as np
import os
from Model.models import predict
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
import sqlite3
import secrets
import re
import time
from Model.lung_cancer.predict_clean import predict_lung_cancer
from Model.breast_cancer.model import predict as predict_breast_cancer
from datetime import datetime
import logging
from chatbot import chatbot

# Configure logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# Get the absolute path of the current directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, 'MEDISYNC-AI-main')
DB_PATH = os.path.join(BASE_DIR, 'users.db')

app = Flask(__name__, 
    static_folder=STATIC_DIR,
    template_folder=STATIC_DIR
)

def _is_debug_enabled():
    return os.getenv('FLASK_DEBUG', '').strip().lower() in ('1', 'true')


def _load_secret_key():
    key = os.getenv('SECRET_KEY', '').strip()
    if key:
        return key
    print(
        "WARNING: SECRET_KEY is not set; using a temporary random key. "
        "Sessions will reset on every restart — set SECRET_KEY for any real deployment."
    )
    return secrets.token_hex(16)


app.secret_key = _load_secret_key()
app.config['SESSION_COOKIE_SECURE'] = os.getenv('SESSION_COOKIE_SECURE', 'False').lower() in ('true', '1', 'yes')
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
app.config['PERMANENT_SESSION_LIFETIME'] = 3600
app.config['DEBUG'] = _is_debug_enabled()


@app.after_request
def add_security_headers(response):
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-Frame-Options'] = 'DENY'
    response.headers['Referrer-Policy'] = 'strict-origin-when-cross-origin'
    return response


# Per-process in-memory login rate limiter (resets on server restart).
LOGIN_RATE_LIMIT_MAX_ATTEMPTS = 5
LOGIN_RATE_LIMIT_WINDOW_SECONDS = 15 * 60
LOGIN_RATE_LIMIT_MAX_KEYS = 1000
_login_attempts = {}
_login_clock = time.monotonic


def _prune_login_attempts(now):
    cutoff = now - LOGIN_RATE_LIMIT_WINDOW_SECONDS
    expired = []
    for k, timestamps in _login_attempts.items():
        recent = [t for t in timestamps if t > cutoff]
        if recent:
            _login_attempts[k] = recent
        else:
            expired.append(k)
    for k in expired:
        del _login_attempts[k]
    while len(_login_attempts) > LOGIN_RATE_LIMIT_MAX_KEYS:
        oldest_key = min(_login_attempts, key=lambda k: _login_attempts[k][-1])
        del _login_attempts[oldest_key]


def _login_rate_key(email):
    client_ip = (request.remote_addr or 'unknown').strip()
    return (client_ip, (email or '').strip().lower())


def _is_login_rate_limited(key, now):
    _prune_login_attempts(now)
    return len(_login_attempts.get(key, ())) >= LOGIN_RATE_LIMIT_MAX_ATTEMPTS


def _record_failed_login(key, now):
    _prune_login_attempts(now)
    _login_attempts.setdefault(key, []).append(now)


def _clear_failed_logins(key):
    _login_attempts.pop(key, None)

# Context processor to make user info available to all templates
@app.context_processor
def inject_user():
    return {
        'is_authenticated': 'user_id' in session,
        'user_name': session.get('user_name', None)
    }

# Dictionary of algorithms
ALGORITHMS = {
    'svm': {'name': 'Support Vector Machine'},
    'logistic': {'name': 'Logistic Regression'},
    'random_forest': {'name': 'Random Forest'}
}

# Available algorithms for each model
LUNG_CANCER_ALGORITHMS = {
    'logistic': {'name': 'Logistic Regression'},
    'random_forest': {'name': 'Random Forest'}
}

BREAST_CANCER_ALGORITHMS = {
    'svm_rbf': {'name': 'SVM (RBF Kernel)'},
    'svm_linear': {'name': 'SVM (Linear Kernel)'},
    'knn': {'name': 'K-Nearest Neighbors'},
    'decision_tree': {'name': 'Decision Tree'},
    'random_forest': {'name': 'Random Forest'},
    'logistic': {'name': 'Logistic Regression'}
}

# Update database connection to use absolute path
def get_db_connection():
    return sqlite3.connect(DB_PATH)

# Initialize database
def init_db():
    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute('''CREATE TABLE IF NOT EXISTS users
                    (id INTEGER PRIMARY KEY AUTOINCREMENT,
                    first_name TEXT NOT NULL,
                    last_name TEXT NOT NULL,
                    email TEXT UNIQUE NOT NULL,
                    password TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
        c.execute('''CREATE TABLE IF NOT EXISTS health_checks
                    (id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    check_type TEXT NOT NULL,
                    algorithm TEXT NOT NULL,
                    prediction INTEGER NOT NULL,
                    probability REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users (id))''')
        c.execute('''CREATE TABLE IF NOT EXISTS health_metrics
                    (id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    metric_type TEXT NOT NULL,
                    value REAL NOT NULL,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users (id))''')
        c.execute('''CREATE TABLE IF NOT EXISTS chat_history
                    (id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER,
                    sender TEXT,
                    message TEXT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users (id))''')
        c.execute('''CREATE TABLE IF NOT EXISTS contact_messages
                    (id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    message TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users (id))''')
        c.execute('''CREATE TABLE IF NOT EXISTS feedback
                    (id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    message TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users (id))''')
        conn.commit()
        conn.close()
    except Exception as e:
        logger.error(f"Database initialization error: {str(e)}")

# Login required decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login', next=request.url))
        return f(*args, **kwargs)
    return decorated_function

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/<path:path>')
def serve_static(path):
    # If it's an HTML file, check if it needs authentication
    if path.endswith('.html'):
        # Allow access to login and signup pages without authentication
        if path in ['login.html', 'signup.html']:
            return render_template(path)
        # All other HTML pages require authentication
        elif 'user_id' not in session:
            return redirect(url_for('login'))
        return render_template(path)
    # Serve static files (images, CSS, JS, etc.)
    return send_from_directory(STATIC_DIR, path)

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        first_name = request.form.get('first_name')
        last_name = request.form.get('last_name')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')

        if not all([first_name, last_name, email, password, confirm_password]):
            return render_template('signup.html', error="All fields are required")

        if len(password) < 8:
            return render_template('signup.html', error="Password must be at least 8 characters.")

        if len(password) > 128:
            return render_template('signup.html', error="Password must be 128 characters or fewer.")

        if password != confirm_password:
            return render_template('signup.html', error="Passwords do not match")

        hashed_password = generate_password_hash(password)

        try:
            conn = get_db_connection()
            c = conn.cursor()
            c.execute('INSERT INTO users (first_name, last_name, email, password) VALUES (?, ?, ?, ?)',
                     (first_name, last_name, email, hashed_password))
            conn.commit()
            conn.close()

            flash("Account created. Please log in.", "success")
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            return render_template('signup.html', error="Email already exists")
        except Exception as e:
            return render_template('signup.html', error=f"An error occurred: {str(e)}")

    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')

        if not email or not password:
            return render_template('login.html', error="Email and password are required")

        now = _login_clock()
        rate_key = _login_rate_key(email)
        if _is_login_rate_limited(rate_key, now):
            return (
                render_template(
                    'login.html',
                    error="Too many failed attempts. Please wait a few minutes and try again.",
                ),
                429,
            )

        try:
            conn = get_db_connection()
            c = conn.cursor()
            c.execute('SELECT * FROM users WHERE email = ?', (email,))
            user = c.fetchone()
            conn.close()

            if user and check_password_hash(user[4], password):
                _clear_failed_logins(rate_key)
                session.clear()
                session['user_id'] = user[0]
                session['user_name'] = f"{user[1]} {user[2]}"
                session['email'] = user[3]
                session['joined_date'] = user[5]
                session.permanent = True
                
                next_page = request.args.get('next')
                return redirect(next_page or url_for('home'))
            else:
                _record_failed_login(rate_key, now)
                return render_template('login.html', error="Invalid email or password")

        except Exception as e:
            return render_template('login.html', error=f"An error occurred: {str(e)}")

    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/lung-cancer-prediction')
@login_required
def lung_cancer_prediction():
    return render_template('lung-cancer-prediction.html', algorithms=LUNG_CANCER_ALGORITHMS)

@app.route('/breast-cancer-prediction')
@login_required
def breast_cancer_prediction():
    return render_template('breast-cancer-prediction.html', algorithms=BREAST_CANCER_ALGORITHMS)

@app.route('/predict_lung_cancer', methods=['POST'])
@login_required
def predict_lung():
    try:
        data = request.form
        # Match train_clean.py LabelEncoder({'M', 'F'}): Female = 0, Male = 1.
        # Form submits 1 (Male) and 2 (Female); symptoms submit 1 (No) -> 0, 2 (Yes) -> 1.
        gender = 1 if int(data['gender']) == 1 else 0
        features = [gender, int(data['age'])]
        for key in ['smoking', 'yellow_fingers', 'anxiety', 'peer_pressure', 'chronic_disease',
                    'fatigue', 'allergy', 'wheezing', 'alcohol', 'coughing',
                    'shortness_of_breath', 'swallowing_difficulty', 'chest_pain']:
            features.append(1 if int(data[key]) == 2 else 0)
        import sys
        print("Features after conversion:", features, file=sys.stdout, flush=True)
        # Make prediction
        prediction, probability = predict_lung_cancer(features)
        result = {'prediction': prediction, 'probability': probability, 'error': None}
        print("\nDebug: Prediction result:", result, file=sys.stdout, flush=True)
        # Check if prediction was successful
        if result.get('error') or result.get('prediction') is None:
            return render_template('lung-cancer-prediction.html',
                                error=f"An error occurred during prediction: {result.get('error', 'Unknown error')}",
                                algorithms=LUNG_CANCER_ALGORITHMS)
        # Store the health check result
        try:
            conn = get_db_connection()
            c = conn.cursor()
            c.execute('''
                INSERT INTO health_checks (user_id, check_type, algorithm, prediction, probability)
                VALUES (?, ?, ?, ?, ?)
            ''', (session['user_id'], 'lung_cancer', 'logistic_regression_clean', result['prediction'], result['probability']))
            lung_health = 100 - (result['probability'] * 100) if result['probability'] else 95
            c.execute('''
                INSERT OR REPLACE INTO health_metrics (user_id, metric_type, value)
                VALUES (?, 'lung', ?)
            ''', (session['user_id'], lung_health))
            conn.commit()
            conn.close()
        except Exception as db_error:
            logger.error(f"Database error: {str(db_error)}")
            return render_template('lung-cancer-prediction.html',
                                error="Failed to save prediction results",
                                algorithms=LUNG_CANCER_ALGORITHMS)
        # Generate health message based on prediction
        if result['prediction'] == 1:  # High Risk
            health_message = """
                <p>Based on the provided symptoms, there may be an elevated risk of lung cancer. 
                Please consult with a healthcare professional for a thorough evaluation.</p>
                <ul>
                    <li>Schedule an appointment with your doctor</li>
                    <li>Discuss your symptoms and risk factors</li>
                    <li>Consider getting a chest X-ray or CT scan</li>
                </ul>
            """
        else:  # Low Risk
            health_message = """
                <p>Based on the provided symptoms, the risk of lung cancer appears to be lower. 
                However, it's important to:</p>
                <ul>
                    <li>Maintain regular check-ups with your healthcare provider</li>
                    <li>Avoid smoking and exposure to secondhand smoke</li>
                    <li>Report any new or worsening symptoms to your doctor</li>
                </ul>
            """
        # Calculate the confidence percentage
        if result['prediction'] == 1:  # High Risk
            confidence = result['probability']
            confidence_text = f"{confidence*100:.1f}%"
        else:  # Low Risk
            confidence = 1 - result['probability']
            scaled_confidence = 0.7 + (confidence * 0.3)  # Scale between 70-100%
            confidence_text = f"{scaled_confidence*100:.1f}%"
        return render_template('lung-cancer-prediction.html',
                             result={'prediction': 'High Risk' if result['prediction'] == 1 else 'Low Risk',
                                     'probability': confidence_text,
                                     'health_message': health_message,
                                     'algorithm': 'Logistic Regression (Clean)'},
                             algorithms=LUNG_CANCER_ALGORITHMS)
    except Exception as e:
        import sys
        print("\nDebug: Error occurred:", file=sys.stdout, flush=True)
        import traceback
        print(traceback.format_exc(), file=sys.stdout, flush=True)
        return render_template('lung-cancer-prediction.html',
                             error=f"An error occurred: {str(e)}",
                             algorithms=LUNG_CANCER_ALGORITHMS)

@app.route('/predict_breast_cancer', methods=['POST'])
@login_required
def predict_breast():
    try:
        # Get form data and selected algorithm
        data = request.form
        algorithm = data.get('algorithm', 'svm_rbf')
        
        # Convert form data to feature array
        features = [
            # Mean values
            float(data['radius_mean']), float(data['texture_mean']), 
            float(data['perimeter_mean']), float(data['area_mean']),
            float(data['smoothness_mean']), float(data['compactness_mean']),
            float(data['concavity_mean']), float(data['concave_points_mean']),
            float(data['symmetry_mean']), float(data['fractal_dimension_mean']),
            
            # Standard error values
            float(data['radius_se']), float(data['texture_se']),
            float(data['perimeter_se']), float(data['area_se']),
            float(data['smoothness_se']), float(data['compactness_se']),
            float(data['concavity_se']), float(data['concave_points_se']),
            float(data['symmetry_se']), float(data['fractal_dimension_se']),
            
            # Worst values
            float(data['radius_worst']), float(data['texture_worst']),
            float(data['perimeter_worst']), float(data['area_worst']),
            float(data['smoothness_worst']), float(data['compactness_worst']),
            float(data['concavity_worst']), float(data['concave_points_worst']),
            float(data['symmetry_worst']), float(data['fractal_dimension_worst'])
        ]
        
        # Make prediction
        result = predict_breast_cancer(features, algorithm)
        
        # Only insert if prediction is not None and no error
        if result.get('error') or result.get('prediction') is None:
            return render_template('breast-cancer-prediction.html',
                                 error=f"An error occurred during prediction: {result.get('error', 'Unknown error')}",
                                 algorithms=BREAST_CANCER_ALGORITHMS)
        
        # Store the health check result using context manager
        try:
            with get_db_connection() as conn:
                c = conn.cursor()
                c.execute('''
                    INSERT INTO health_checks (user_id, check_type, algorithm, prediction, probability)
                    VALUES (?, ?, ?, ?, ?)
                ''', (session['user_id'], 'breast_cancer', algorithm, result['prediction'], result['probability']))
                conn.commit()
        except Exception as db_error:
            logger.error(f"Database error: {str(db_error)}")
            return render_template('breast-cancer-prediction.html',
                                 error="Failed to save prediction results",
                                 algorithms=BREAST_CANCER_ALGORITHMS)
        
        # Generate health message based on prediction
        if result['prediction'] == 1:
            health_message = """
                <p>Based on the diagnostic measurements, there may be indicators suggesting malignancy. 
                It is crucial to:</p>
                <ul>
                    <li>Consult with a specialist immediately</li>
                    <li>Schedule additional diagnostic tests</li>
                    <li>Discuss treatment options with your healthcare team</li>
                </ul>
            """
        else:
            health_message = """
                <p>Based on the diagnostic measurements, the indicators suggest benign characteristics. 
                However, it's important to:</p>
                <ul>
                    <li>Continue regular breast cancer screenings</li>
                    <li>Maintain routine check-ups with your healthcare provider</li>
                    <li>Be aware of any changes in breast tissue</li>
                </ul>
            """
        
        return render_template('breast-cancer-prediction.html',
                             result={'prediction': 'Malignant' if result['prediction'] == 1 else 'Benign',
                                     'probability': f"{result['probability']*100:.1f}%" if result['probability'] else None,
                                     'health_message': health_message,
                                     'algorithm': BREAST_CANCER_ALGORITHMS[algorithm]},
                             algorithms=BREAST_CANCER_ALGORITHMS)
    except Exception as e:
        print("\nDebug: Error occurred:")
        import traceback
        print(traceback.format_exc())
        return render_template('breast-cancer-prediction.html',
                             error=f"An error occurred: {str(e)}",
                             algorithms=BREAST_CANCER_ALGORITHMS)

@app.route('/ai-diagnosis')
@login_required
def ai_diagnosis():
    return render_template('ai-diagnosis.html')

@app.route('/profile')
@login_required
def profile():
    # Get current time
    now = datetime.now()
    
    # Get user's health checks from database
    conn = get_db_connection()
    c = conn.cursor()
    
    # Get total health checks
    c.execute('''
        SELECT COUNT(*) 
        FROM health_checks 
        WHERE user_id = ?
    ''', (session['user_id'],))
    health_checks = c.fetchone()[0]
    
    # Get recent health checks
    c.execute('''
        SELECT DISTINCT check_type, algorithm, prediction, probability, created_at,
               ROW_NUMBER() OVER (PARTITION BY check_type, algorithm, prediction ORDER BY created_at DESC) as rn
        FROM health_checks 
        WHERE user_id = ? 
        ORDER BY created_at DESC
    ''', (session['user_id'],))
    all_checks = c.fetchall()
    
    # Filter out duplicate entries within short time periods
    recent_checks = []
    seen = set()
    for check in all_checks:
        # Create a key from relevant fields
        key = (check[0], check[1], check[2], check[3])
        # Only add if we haven't seen this exact check recently
        if key not in seen:
            seen.add(key)
            # Convert timestamp string to datetime
            try:
                check_time = datetime.strptime(check[4], '%Y-%m-%d %H:%M:%S')
                recent_checks.append((check[0], check[1], check[2], check[3], check_time))
            except (ValueError, TypeError):
                continue
            
    # Limit to 5 most recent unique checks
    recent_checks = recent_checks[:5]
    
    # Get health metrics
    c.execute('''
        SELECT metric_type, value 
        FROM health_metrics 
        WHERE user_id = ?
    ''', (session['user_id'],))
    metrics = c.fetchall()
    
    # Convert metrics to dictionary
    health_metrics = {
        'heart': 0,
        'lung': 0,
        'neural': 0,
        'immunity': 0
    }
    for metric in metrics:
        health_metrics[metric[0]] = float(metric[1])
    
    # Calculate overall health score (average of all metrics)
    health_score = sum(health_metrics.values()) / len(health_metrics)
    
    c.close()
    conn.close()
    
    return render_template('profile.html',
        user_name=session.get('user_name'),
        health_checks=health_checks,
        health_score=round(health_score, 1),
        health_metrics=health_metrics,
        recent_checks=recent_checks,
        now=now  # Pass current time to template
    )

@app.route('/features')
def features():
    return render_template('features.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/solutions')
def solutions():
    return render_template('solutions.html')

@app.route('/research')
def research():
    return render_template('research.html')

EMAIL_PATTERN = re.compile(r'^[^@\s]+@[^@\s]+\.[^@\s]+$')

@app.route('/contact', methods=['GET', 'POST'])
@login_required
def contact():
    if request.method == 'GET':
        return render_template('contact.html')

    payload = request.get_json(silent=True) if request.is_json else request.form
    payload = payload or {}

    name = str(payload.get('name', '') or '').strip()
    email = str(payload.get('email', '') or '').strip()
    subject = str(payload.get('subject', '') or '').strip()
    message = str(payload.get('message', '') or '').strip()

    if not name:
        return jsonify({'ok': False, 'field': 'name', 'error': 'Please enter your name.'}), 400
    if len(name) > 100:
        return jsonify({'ok': False, 'field': 'name', 'error': 'Name must be 100 characters or fewer.'}), 400
    if not email:
        return jsonify({'ok': False, 'field': 'email', 'error': 'Please enter your email address.'}), 400
    if len(email) > 254 or not EMAIL_PATTERN.match(email):
        return jsonify({'ok': False, 'field': 'email', 'error': 'Please enter a valid email address.'}), 400
    if not subject:
        return jsonify({'ok': False, 'field': 'subject', 'error': 'Please enter a subject.'}), 400
    if len(subject) > 150:
        return jsonify({'ok': False, 'field': 'subject', 'error': 'Subject must be 150 characters or fewer.'}), 400
    if not message:
        return jsonify({'ok': False, 'field': 'message', 'error': 'Please enter a message.'}), 400
    if len(message) > 2000:
        return jsonify({'ok': False, 'field': 'message', 'error': 'Message must be 2000 characters or fewer.'}), 400

    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute(
            'INSERT INTO contact_messages (user_id, name, email, subject, message) VALUES (?, ?, ?, ?, ?)',
            (session['user_id'], name, email, subject, message)
        )
        conn.commit()
        conn.close()
        return jsonify({'ok': True, 'message': 'Your message has been sent.'}), 200
    except Exception:
        logger.error("Contact submission database error")
        return jsonify({'ok': False, 'error': 'Your message could not be sent. Please try again.'}), 500

@app.route('/feedback', methods=['POST'])
@login_required
def submit_feedback():
    payload = request.get_json(silent=True) if request.is_json else request.form
    payload = payload or {}

    raw = payload.get('feedback')
    if raw is None:
        raw = payload.get('message', '')
    message = str(raw or '').strip()

    if not message:
        return jsonify({'ok': False, 'field': 'feedback', 'error': 'Please enter your feedback.'}), 400
    if len(message) > 2000:
        return jsonify({'ok': False, 'field': 'feedback', 'error': 'Feedback must be 2000 characters or fewer.'}), 400

    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute(
            'INSERT INTO feedback (user_id, message) VALUES (?, ?)',
            (session['user_id'], message)
        )
        conn.commit()
        conn.close()
        return jsonify({'ok': True, 'message': 'Thank you for your feedback.'}), 200
    except Exception:
        logger.error("Feedback submission database error")
        return jsonify({'ok': False, 'error': 'Could not save your feedback. Please try again.'}), 500

@app.route('/chat')
@login_required
def chat():
    user_id = session['user_id']
    conn = get_db_connection()
    c = conn.cursor()
    c.execute('SELECT sender, message, timestamp FROM chat_history WHERE user_id = ? ORDER BY timestamp ASC', (user_id,))
    history = c.fetchall()
    conn.close()
    return render_template('chat.html', history=history)

@app.route('/api/chat', methods=['POST'])
@login_required
def chat_message():
    try:
        user_id = session['user_id']
        data = request.get_json()
        user_message = data.get('message', '')
        if not user_message:
            return jsonify({'error': 'No message provided'}), 400
        # Save user message
        conn = get_db_connection()
        c = conn.cursor()
        c.execute('INSERT INTO chat_history (user_id, sender, message) VALUES (?, ?, ?)', (user_id, 'user', user_message))
        conn.commit()
        # Get assistant response
        response = chatbot.get_response(user_message)
        # Save assistant message
        c.execute('INSERT INTO chat_history (user_id, sender, message) VALUES (?, ?, ?)', (user_id, 'assistant', response))
        conn.commit()
        conn.close()
        return jsonify({'response': response})
    except Exception as e:
        logger.error(f"Chat error: {str(e)}")
        return jsonify({'error': 'An error occurred while processing your message'}), 500

@app.route('/api/chat/clear', methods=['POST'])
@login_required
def clear_chat_history():
    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute('DELETE FROM chat_history WHERE user_id = ?', (session['user_id'],))
        conn.commit()
        conn.close()
        return jsonify({'ok': True, 'cleared': True}), 200
    except Exception:
        logger.error("Chat clear database error")
        return jsonify({'ok': False, 'error': 'Could not clear chat history. Please try again.'}), 500

@app.template_filter('datetime')
def format_datetime(value):
    """Format a datetime object to a relative time string."""
    now = datetime.now()
    diff = now - value
    
    if diff.days > 7:
        return value.strftime('%B %d, %Y')
    elif diff.days > 0:
        return f"{diff.days} days ago"
    elif diff.seconds > 3600:
        hours = diff.seconds // 3600
        return f"{hours} hours ago"
    elif diff.seconds > 60:
        minutes = diff.seconds // 60
        return f"{minutes} minutes ago"
    else:
        return "just now"

@app.route('/blog')
def blog():
    return render_template('blog.html')

@app.errorhandler(404)
def page_not_found(e):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_server_error(e):
    return render_template('500.html'), 500


init_db()

if __name__ == '__main__':
    host = os.getenv('HOST', '127.0.0.1').strip() or '127.0.0.1'
    app.run(host=host, debug=_is_debug_enabled())
