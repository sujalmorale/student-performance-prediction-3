import os
import sys
import threading
import time
import webbrowser

# Fix Windows console UTF-8 output if needed
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

def main():
    print("==========================================================================")
    print("  STARTING STUDENT PERFORMANCE PREDICTION SYSTEM (SCIKIT-LEARN ML)")
    print("==========================================================================")
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(base_dir)
    
    rf_model_path = os.path.join(base_dir, 'models', 'student_rf_model.joblib')
    if not os.path.exists(rf_model_path):
        print("[1/2] Initializing Scikit-Learn Model Training Pipeline...")
        try:
            from train_model import train_and_save_models
            train_and_save_models()
        except Exception as e:
            print(f"Notice during model setup: {e}")
    else:
        print("[1/2] Scikit-Learn Models & Metadata Checkpoint Loaded OK.")
        
    print("[2/2] Launching Web Application & API Server on http://127.0.0.1:5000...")
    
    def open_browser():
        time.sleep(1.2)
        webbrowser.open("http://127.0.0.1:5000")

    threading.Thread(target=open_browser, daemon=True).start()

    try:
        from app import app
        app.run(host='0.0.0.0', port=5000, debug=False)
    except KeyboardInterrupt:
        print("\nServer stopped.")
    except Exception as e:
        print(f"Error starting server: {e}")

if __name__ == '__main__':
    main()
