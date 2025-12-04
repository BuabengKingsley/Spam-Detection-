import tensorflow as tf
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences
from flask import Flask, request, render_template

# --- Configuration (MUST MATCH YOUR TRAINING) ---
MAX_LEN = 100 
FINAL_THRESHOLD = 0.90 # Your optimized threshold
MODEL_PATH = './spam_detector_model.h5' 
TOKENIZER_PATH = './tokenizer.pickle'

# --- Load Model and Tokenizer (Only once when the app starts) ---
try:
    loaded_model = tf.keras.models.load_model(MODEL_PATH)
    with open(TOKENIZER_PATH, 'rb') as handle:
        loaded_tokenizer = pickle.load(handle)
    print("--- Model and Tokenizer Loaded for Web App ---")
except Exception as e:
    print(f"ERROR: Could not load deployment files. Check your paths! Error: {e}")
    exit()

# --- Prediction Logic ---
def classify_email(text_input):
    """Preprocesses text and returns prediction dictionary."""
    sequence = loaded_tokenizer.texts_to_sequences([text_input])
    padded = pad_sequences(sequence, maxlen=MAX_LEN, padding='post', truncating='post')
    
    probability = loaded_model.predict(padded, verbose=0)[0][0]
    
    classification = "SPAM 🔴" if probability >= FINAL_THRESHOLD else "HAM 🟢"
    
    return {
        "score": float(probability),
        "classification": classification,
        "is_spam": classification.startswith("SPAM")
    }

# --- Flask Setup ---
app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction_result = None
    email_text = ""
    
    if request.method == 'POST':
        email_text = request.form['email_content']
        if email_text:
            prediction_result = classify_email(email_text)
    
    # Renders the HTML page, passing the prediction data to it
    return render_template('index.html', result=prediction_result, email=email_text)

if __name__ == '__main__':
    # Flask will be available at http://127.0.0.1:5000/
    app.run(debug=True)