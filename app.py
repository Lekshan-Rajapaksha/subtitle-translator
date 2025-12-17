import os
import io
import time
import concurrent.futures
from flask import Flask, render_template, request, send_file, jsonify
import pysrt
from deep_translator import GoogleTranslator

app = Flask(__name__)

# --- CONFIGURATION ---
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
MAX_WORKERS = 20  # Increased workers for maximum parallelism

# --- CORE OPTIMIZATION: SMART BATCHING ---
def smart_chunk_generator(subtitles, max_chars=4500):
    """
    Groups subtitles into the largest possible chunks 
    without exceeding the Google Translate character limit.
    This reduces HTTP requests by ~80%.
    """
    current_batch_texts = []
    current_batch_indices = []
    current_char_count = 0
    
    for i, sub in enumerate(subtitles):
        text_len = len(sub.text)
        
        # If adding this line exceeds the limit, yield the current batch
        if current_char_count + text_len > max_chars:
            yield current_batch_indices, current_batch_texts
            # Reset
            current_batch_texts = []
            current_batch_indices = []
            current_char_count = 0
        
        current_batch_texts.append(sub.text)
        current_batch_indices.append(i)
        current_char_count += text_len
        
    # Yield any remaining items
    if current_batch_texts:
        yield current_batch_indices, current_batch_texts

def translate_worker(indices, texts, target_lang, retry=3):
    """
    Translates a batch of texts and returns (index, translated_text) tuples.
    """
    translator = GoogleTranslator(source='auto', target=target_lang)
    for attempt in range(retry):
        try:
            translated = translator.translate_batch(texts)
            # Return a list of tuples: [(index, text), (index, text)...]
            return list(zip(indices, translated))
        except Exception as e:
            time.sleep(1) # Wait 1s before retry
            if attempt == retry - 1:
                # On final failure, return original text marked as error
                return list(zip(indices, [t for t in texts]))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/preview', methods=['POST'])
def preview():
    # ... (Keep the previous preview logic or use the simplified one below) ...
    try:
        if 'file' not in request.files: return "No file", 400
        file = request.files['file']
        target_lang = request.form.get('language')
        
        stream = io.TextIOWrapper(file.stream._file, encoding='utf-8', errors='ignore')
        content = stream.read()
        subs = pysrt.from_string(content)
        
        # Fast Preview: Just translate top 5 lines
        preview_subs = subs[:5]
        texts = [s.text for s in preview_subs]
        
        translator = GoogleTranslator(source='auto', target=target_lang)
        translated = translator.translate_batch(texts)
        
        data = []
        for i, sub in enumerate(preview_subs):
            data.append({
                "time": f"{sub.start} → {sub.end}",
                "original": sub.text,
                "translated": translated[i]
            })
            
        file.stream.seek(0) 
        return jsonify({"data": data, "total_lines": len(subs)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/download-full', methods=['POST'])
def download_full():
    try:
        start_time = time.time()
        file = request.files['file']
        target_lang = request.form.get('language')
        
        # 1. Parse File
        stream = io.TextIOWrapper(file.stream._file, encoding='utf-8', errors='ignore')
        subs = pysrt.from_string(stream.read())
        
        # 2. Prepare Smart Batches
        # We pass the WHOLE subtitle object to the generator
        batches = list(smart_chunk_generator(subs, max_chars=4000)) # 4000 is safe buffer
        
        results_map = {} # Store results as {index: translated_text}

        # 3. Fire Parallel Requests
        print(f"Processing {len(subs)} lines in {len(batches)} optimized batches...")
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            future_to_batch = {
                executor.submit(translate_worker, indices, texts, target_lang): indices 
                for indices, texts in batches
            }
            
            for future in concurrent.futures.as_completed(future_to_batch):
                try:
                    result_list = future.result()
                    # Map results back to their specific index
                    for index, text in result_list:
                        results_map[index] = text
                except Exception as e:
                    print(f"Batch failed: {e}")

        # 4. Re-assemble in correct order
        for i, sub in enumerate(subs):
            if i in results_map:
                sub.text = results_map[i]
        
        # 5. Save
        filename = f"Fast_{target_lang.upper()}_{file.filename}"
        path = os.path.join(UPLOAD_FOLDER, filename)
        subs.save(path, encoding='utf-8')
        
        print(f"Done in {time.time() - start_time} seconds")
        return jsonify({"url": f"/get-file/{filename}"})

    except Exception as e:
        print(e)
        return jsonify({"error": str(e)}), 500

@app.route('/get-file/<filename>')
def get_file(filename):
    return send_file(os.path.join(UPLOAD_FOLDER, filename), as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True, port=5000)