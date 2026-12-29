from pathlib import Path
import sys

from flask import Flask, render_template, request, jsonify

# ==========================================================
# Add project root to Python path
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ==========================================================
# Import project modules
# ==========================================================

from src.pdf_reader import extract_text_from_pdf
from src.docx_reader import extract_text_from_docx
from src.preprocessing import clean_text
from src.medical_ner import extract_entities
from src.post_processing import clean_entities
from src.json_formatter import format_entities

# ==========================================================
# Flask App
# ==========================================================

app = Flask(__name__)
# Store the latest extracted results
latest_results = {}

UPLOAD_FOLDER = PROJECT_ROOT / "uploads"
UPLOAD_FOLDER.mkdir(exist_ok=True)

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)

# ==========================================================
# Home Page
# ==========================================================

@app.route("/")
def index():
    return render_template("index.html")


# ==========================================================
# Information Extraction
# ==========================================================

@app.route("/extract", methods=["POST"])
def extract():

    if "file" not in request.files:
        return "No file uploaded."

    uploaded_file = request.files["file"]

    if uploaded_file.filename == "":
        return "Please select a file."

    filename = uploaded_file.filename.lower()

    save_path = UPLOAD_FOLDER / uploaded_file.filename

    uploaded_file.save(save_path)

    # ------------------------------------------------------
    # Read uploaded file
    # ------------------------------------------------------

    if filename.endswith(".pdf"):

        text = extract_text_from_pdf(save_path)

    elif filename.endswith(".docx"):

        text = extract_text_from_docx(save_path)

    elif filename.endswith(".txt"):

        with open(save_path, "r", encoding="utf-8") as file:
            text = file.read()

    else:

        return "Only PDF, DOCX and TXT files are supported."

    # ------------------------------------------------------
    # NLP Pipeline
    # ------------------------------------------------------

    text = clean_text(text)

    entities = extract_entities(text)

    entities = clean_entities(
        entities,
        text=text
    )

    results = format_entities(entities)
    global latest_results
    latest_results = results
    

    # ------------------------------------------------------
    # Display Results
    # ------------------------------------------------------

    return render_template(
        "result.html",
        results=results
    )


# ==========================================================
# Run Application
# ==========================================================
@app.route("/download_json")
def download_json():
    return jsonify(latest_results)

if __name__ == "__main__":
    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )