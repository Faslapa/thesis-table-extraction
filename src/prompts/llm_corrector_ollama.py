import pandas as pd
import json
import requests
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prompts.prompt_templates import get_prompt_for_error

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3"

def correct_table_with_ollama(df, error_type):
    """
    Sends a broken table to Llama 3 via Ollama and returns the fixed version.
    Zero cost — runs completely locally on your Mac.
    
    Input:
    - df: broken table as pandas DataFrame
    - error_type: 'structural', 'completeness', or 'semantic'
    
    Output:
    - fixed table as pandas DataFrame
    - correction notes
    """
    print(f"\n[Ollama] Sending table to Llama 3 for {error_type} correction...")

    prompt = get_prompt_for_error(df, error_type)

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "prompt": prompt,
                "stream": False,
                "temperature": 0
            },
            timeout=120
        )

        raw_response = response.json()["response"].strip()
        print(f"[Ollama] Response received")

        # Strip markdown code blocks if present
        if raw_response.startswith("```"):
            raw_response = raw_response.split("```")[1]
            if raw_response.startswith("json"):
                raw_response = raw_response[4:]

        # Find JSON in response
        start = raw_response.find("{")
        end = raw_response.rfind("}") + 1
        if start != -1 and end != 0:
            raw_response = raw_response[start:end]

        fixed_data = json.loads(raw_response)

        headers = fixed_data["headers"]
        rows = fixed_data["rows"]

        # Fix column mismatch
        num_cols = len(headers)
        clean_rows = []
        for row in rows:
            if len(row) < num_cols:
                row = row + [""] * (num_cols - len(row))
            elif len(row) > num_cols:
                row = row[:num_cols]
            clean_rows.append(row)

        fixed_df = pd.DataFrame(clean_rows, columns=headers)
        notes = fixed_data.get("correction_notes", "No notes provided")
        print(f"[Ollama] Correction notes: {notes}")

        return fixed_df, notes

    except json.JSONDecodeError as e:
        print(f"[Ollama] Failed to parse JSON: {e}")
        return None, "correction failed"

    except Exception as e:
        print(f"[Ollama] Error: {e}")
        return None, "api error"

if __name__ == "__main__":
    print("="*50)
    print("OLLAMA INTEGRATION - TEST RUN")
    print("="*50)

    structural_table = pd.DataFrame([
        ['Cycle Name', 'KI', None, None],
        [None, None, 'Eliminate Stops', 'Decreased Idle'],
        ['2012_2', '3.30', '29.2%', '17.4%'],
        ['2145_1', '0.68', '9.5%', '2.7%']
    ])

    print("\nORIGINAL BROKEN TABLE:")
    print(structural_table)

    fixed_df, notes = correct_table_with_ollama(structural_table, 'structural')

    print("\nFIXED TABLE:")
    print(fixed_df)
    print(f"\nNotes: {notes}")

    print("\n" + "="*50)
    print("OLLAMA TEST COMPLETE")
    print("="*50)
