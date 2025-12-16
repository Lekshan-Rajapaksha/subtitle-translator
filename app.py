import os
import io
import time
import concurrent.futures
from flask import Flask, render_template, request, send_file, jsonify
import pysrt
from deep_translator import GoogleTranslator

app = Flask(__name__)

# Config
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- CONFIGURATION FOR SPEED ---
MAX_WORKERS = 15       # Number of parallel connections (Higher = Faster, but risk of blocking)
BATCH_SIZE = 20        # Lines to translate per request

def chunk_list(data, n):
    """Splits a list into smaller chunks for batch processing."""
    for i in range(0, len(data), n):
        yield data[i:i + n]

def translate_batch_worker(batch_texts, target_lang, retry_count=3):
    """
    Worker function that translates a list of strings.
    Includes auto-retry if the connection drops.
    """
    translator = GoogleTranslator(source='auto', target=target_lang)
    
    for attempt in range(retry_count):
        try:
            # deep_translator handles the list internally
            return translator.translate_batch(batch_texts)
        except Exception as e:
            # If it fails, wait a tiny bit and retry (Exponential Backoff)
            time.sleep(0.5 * (attempt + 1))
            if attempt == retry_count - 1:
                # Final failure: Return original text tagged with [Error]
                print(f"Failed batch: {e}")
                return [f"[{t}]" for t in batch_texts] 

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/translate', methods=['POST'])
def translate_subtitle():
    try:
        # 1. Validation
        if 'file' not in request.files: return "No file", 400
        file = request.files['file']
        target_lang = request.form.get('language')
        if not file or not target_lang: return "Missing data", 400

        # 2. Fast Memory Read
        stream = io.TextIOWrapper(file.stream._file, encoding='utf-8', errors='ignore')
        content = stream.read()
        subs = pysrt.from_string(content)

        # 3. Prepare Batches
        all_texts = [sub.text for sub in subs]
        batches = list(chunk_list(all_texts, BATCH_SIZE))
        
        translated_results = [None] * len(batches)

        # 4. PARALLEL EXECUTION (The Speed Boost)
        print(f"Starting translation of {len(subs)} lines with {MAX_WORKERS} threads...")
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            future_to_index = {
                executor.submit(translate_batch_worker, batch, target_lang): i 
                for i, batch in enumerate(batches)
            }
            
            for future in concurrent.futures.as_completed(future_to_index):
                index = future_to_index[future]
                try:
                    translated_results[index] = future.result()
                except Exception as e:
                    translated_results[index] = batches[index] # Safety Fallback

        # 5. Reassemble
        # Flatten the list of lists into a single list of text
        final_texts = [text for batch in translated_results if batch for text in batch]

        for i, sub in enumerate(subs):
            if i < len(final_texts):
                sub.text = final_texts[i]

        # 6. Save & Return
        output_filename = f"Translated_{target_lang.upper()}_{file.filename}"
        output_path = os.path.join(UPLOAD_FOLDER, output_filename)
        subs.save(output_path, encoding='utf-8')

        return jsonify({"download_url": f"/download/{output_filename}"})

    except Exception as e:
        print(e)
        return jsonify({"error": str(e)}), 500

@app.route('/download/<filename>')
def download_file(filename):
    return send_file(os.path.join(UPLOAD_FOLDER, filename), as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True, port=5000)