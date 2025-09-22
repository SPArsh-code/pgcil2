import json
import os
import base64
import tempfile
import requests
from flask import Flask, request, jsonify
from openai import AzureOpenAI

# Flask app setup
app = Flask(__name__)

# OCR.Space API endpoint and key
OCR_SPACE_API_URL = 'https://api.ocr.space/parse/image'
OCR_API_KEY = os.getenv("OCR_API_KEY", "YOUR_OCR_KEY")  # Replace with env var in Render

# Azure OpenAI configuration (use Render env vars for secrets)
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5-chat")
API_VERSION = os.getenv("API_VERSION", "2024-12-01-preview")

# Initialize Azure OpenAI client
azure_client = AzureOpenAI(
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY,
    api_version=API_VERSION
)

# Function to process the image with OCR.Space API
def process_image_with_ocr_space(file_path):
    with open(file_path, 'rb') as f:
        payload = {'apikey': OCR_API_KEY, 'language': 'eng'}
        files = {'file': f}
        response = requests.post(OCR_SPACE_API_URL, data=payload, files=files)

    if response.status_code == 200:
        result = response.json()
        if result.get("OCRExitCode") == 1:
            return result.get("ParsedResults")[0].get("ParsedText", "")
        return f"Error: {result.get('ErrorMessage', 'OCR failed')}"
    return f"Error: {response.status_code} - {response.text}"

# Function to process text with Azure OpenAI
def process_with_azure_openai(extracted_text):
    prompt = (
        "The following text contains invoice details. "
        "Extract fields in valid JSON only. No explanation. "
        "Header: BILLING_NAME, INVOICE_NUMBER, INVOICE_DATE, VENDOR_GSTN, "
        "VENDOR_NAME, IRN, CGST, SGST, IGST, GSTIN, TOTAL_AMOUNT, TOTAL_TAX_AMOUNT. "
        "Item: HSN, NAME, QUANTITY, UNIT_PRICE, AMOUNT. "
        "Use {\"Header\": {...}, \"Item\": [{...}]} and null for missing values. "
        f"Text:\n{extracted_text}"
    )
    response = azure_client.chat.completions.create(
        model=AZURE_OPENAI_DEPLOYMENT,
        messages=[
            {"role": "system", "content": "Extract structured data in JSON from invoice text. Output valid JSON only."},
            {"role": "user", "content": prompt}
        ],
        max_tokens=2000,
        temperature=0.1
    )
    response_content = response.choices[0].message.content.strip()
    if response_content.startswith("```json"):
        response_content = response_content[7:-3].strip()
    elif response_content.startswith("```"):
        response_content = response_content[3:-3].strip()
    return json.loads(response_content)

# Route to handle PDF hex input
@app.route("/process-pdf", methods=["POST"])
def process_pdf_hex():
    try:
        data = request.get_json()
        if not data or "pdf_hex" not in data:
            return jsonify({"error": "Missing 'pdf_hex' field"}), 400

        pdf_hex = data["pdf_hex"]
        pdf_bytes = bytes.fromhex(pdf_hex)

        # Save to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(pdf_bytes)
            tmp_path = tmp.name

        # OCR
        extracted_text = process_image_with_ocr_space(tmp_path)
        if extracted_text.startswith("Error"):
            return jsonify({"error": extracted_text}), 500

        # AI Processing
        structured_data = process_with_azure_openai(extracted_text)

        os.remove(tmp_path)
        return jsonify(structured_data)

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Health check
@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({"status": "healthy", "azure_deployment": AZURE_OPENAI_DEPLOYMENT})

# Main entry
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
