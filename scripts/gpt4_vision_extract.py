import base64
import json
import os
from openai import OpenAI
from dotenv import load_dotenv
from pdf2image import convert_from_path
import pandas as pd

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def extract_table_with_gpt4_vision(pdf_path):
    """
    Convert PDF page to image and send to GPT-4 Vision.
    GPT-4 Vision can read tables directly from images.
    """
    print(f"[Vision] Converting PDF to image...")
    images = convert_from_path(pdf_path, dpi=200)
    img = images[0]
    
    # Save as temp image
    img_path = "results/temp_page.jpg"
    os.makedirs("results", exist_ok=True)
    img.save(img_path, "JPEG")
    
    # Encode to base64
    with open(img_path, "rb") as f:
        img_data = base64.b64encode(f.read()).decode("utf-8")
    
    print("[Vision] Sending to GPT-4 Vision...")
    
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{img_data}"
                        }
                    },
                    {
                        "type": "text",
                        "text": """Extract the table from this image. 
Return ONLY a valid JSON object in this format:
{
  "headers": ["col1", "col2", "col3"],
  "rows": [
    ["val1", "val2", "val3"],
    ["val1", "val2", "val3"]
  ]
}
Include all rows and columns exactly as they appear. For merged headers, use the most specific header name."""
                    }
                ]
            }
        ],
        max_tokens=1000
    )
    
    raw = response.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    
    data = json.loads(raw)
    df = pd.DataFrame(data["rows"], columns=data["headers"])
    return df

# Test on complex table PDF
df = extract_table_with_gpt4_vision("data/raw_pdfs/test_complex_table.pdf")
print("GPT-4 VISION EXTRACTED TABLE:")
print(df.to_string(index=False))

os.makedirs("results/ocr_examples", exist_ok=True)
df.to_csv("results/ocr_examples/complex_table_gpt4_vision.csv", index=False)
print("\nSaved.")
