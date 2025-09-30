import os
import base64
import tempfile
import fitz  # PyMuPDF
import pytesseract
from flask import Flask, request, jsonify
from PIL import Image
from openai import AzureOpenAI
import pymupdf





# Flask app
app = Flask(__name__)

# Azure OpenAI configuration (from environment variables)

AZURE_OPENAI_ENDPOINT = "https://rohit-mfksfwzi-eastus2.cognitiveservices.azure.com/openai/deployments/gpt-5-chat/chat/completions?api-version=2025-01-01-preview/"
AZURE_OPENAI_API_KEY = "6q0eh5JfllAK2zCFmr91EUQgSRyZPpW34yrPmxFSYXbrh1rJ6tm0JQQJ99BIACHYHv6XJ3w3AAAAACOGJEGO"
AZURE_OPENAI_DEPLOYMENT = "gpt-5-chat"
API_VERSION = "2024-12-01-preview"

# Initialize Azure OpenAI client
azure_client = AzureOpenAI(
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY,
    api_version=API_VERSION
)

@app.route("/extract", methods=["POST"])
def extract_invoice():
    try:
        data = request.get_json()

        # Take base64-encoded PDF
        base64_pdf = data.get("base64Code")
        if not base64_pdf:
            return jsonify({"error": "Missing base64Code"}), 400

        # Decode base64 → PDF
        pdf_bytes = base64.b64decode(base64_pdf)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_pdf:
            tmp_pdf.write(pdf_bytes)
            tmp_pdf.flush()
            pdf_path = tmp_pdf.name

        # Extract text using pytesseract
        doc = fitz.open(pdf_path)
        extracted_text = ""
        for page in doc:
            pix = page.get_pixmap()
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            extracted_text += pytesseract.image_to_string(img)

        # Build AI prompt
        prompt = (
            "The following text contains invoice details. "
            "Extract fields in valid JSON only. No explanation. "
            "Header: Date, VendorName, BillingName, TotalAmount, InvoiceNumber, "
            "IRN, GSTN, VendorGSTN, Sgst, Cgst, Igst, TotalTaxAmount. "
            "LineItems: Name, HSN, Quantity, UnitPrice, Amount. "
            "Use {\"Header\": {...}, \"LineItems\": [{...}]} and null for missing values. "
            f"Text:\n{extracted_text}"
        )

        # Send to Azure OpenAI
        response = azure_client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=[
                {"role": "system", "content": "Extract structured data in JSON from invoice text. Output valid JSON only."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=2000,
            temperature=0
        )

        ai_text = response.choices[0].message.content.strip()

        # Clean JSON if wrapped in markdown
        if ai_text.startswith("```json"):
            ai_text = ai_text[7:-3].strip()
        elif ai_text.startswith("```"):
            ai_text = ai_text[3:-3].strip()

        return jsonify({"result": ai_text})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
