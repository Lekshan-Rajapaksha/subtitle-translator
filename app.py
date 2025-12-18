import os
import io
import json
import concurrent.futures
from flask import Flask, render_template, request, Response
import pysrt
from deep_translator import GoogleTranslator

app = Flask(__name__)

# --- CONFIGURATION ---
# 20 Workers is the sweet spot for speed vs stability
MAX_WORKERS = 20
# We batch by line count now (safer than char count for stability)
BATCH_SIZE = 30 

def chunk_generator(subs):
    """Splits subtitles into safe batches of 30 lines."""
    for i in range(0, len(subs), BATCH_SIZE):
        batch = subs[i:i + BATCH_SIZE]
        indices = [s.index for s in batch]
        texts = [s.text for s in batch]
        yield indices, texts

def translate_swarm(indices, texts, target_lang):
    """
    Worker function. 
    Uses a fresh Translator instance for every thread to avoid session blocking.
    """
    try:
        translator = GoogleTranslator(source='auto', target=target_lang)
        # deep_translator handles batching natively
        translated = translator.translate_batch(texts)
        return list(zip(indices, texts, translated))
    except Exception as e:
        # Retry once with a tiny delay if failed
        try:
            import time
            time.sleep(1)
            translator = GoogleTranslator(source='auto', target=target_lang)
            translated = translator.translate_batch(texts)
            return list(zip(indices, texts, translated))
        except:
            # Final fallback (mark as error)
            return list(zip(indices, texts, [f"[ERR] {t}" for t in texts]))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/stream-translate', methods=['POST'])
def stream_translate():
    try:
        if 'file' not in request.files: return "No file", 400
        
        file = request.files['file']
        target_lang = request.form.get('language')
        
        # 1. Parse File
        stream = io.TextIOWrapper(file.stream._file, encoding='utf-8', errors='ignore')
        subs = pysrt.from_string(stream.read())
        total_subs = len(subs)

        # 2. Map timecodes (Index -> Start, End)
        time_map = {sub.index: (str(sub.start), str(sub.end)) for sub in subs}

        def generate():
            # Signal Meta
            yield json.dumps({"type": "meta", "total": total_subs}) + "\n"

            # 3. Create Batches
            batches = list(chunk_generator(subs))
            
            # 4. SWARM EXECUTION
            # We map futures to their original order to ensure data integrity, 
            # even though we stream results as soon as they finish.
            with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                
                # Submit all tasks
                future_to_batch = {
                    executor.submit(translate_swarm, indices, texts, target_lang): indices 
                    for indices, texts in batches
                }
                
                for future in concurrent.futures.as_completed(future_to_batch):
                    try:
                        results = future.result() 
                        
                        # Build Response
                        final_chunk = []
                        for idx, orig, trans in results:
                            start, end = time_map.get(idx, ("00:00:00,000", "00:00:00,000"))
                            final_chunk.append({
                                "i": idx,
                                "s": start,
                                "e": end,
                                "o": orig,
                                "t": trans
                            })
                        
                        # Stream immediately
                        yield json.dumps({"type": "data", "chunk": final_chunk}) + "\n"
                            
                    except Exception as e:
                        print(f"Batch Error: {e}")

            # Signal Done
            yield json.dumps({"type": "done"}) + "\n"

        return Response(generate(), mimetype='application/json')
    
    except Exception as e:
        return str(e), 500

if __name__ == '__main__':
    # Threaded=True is critical
    app.run(debug=True, port=5000, threaded=True)