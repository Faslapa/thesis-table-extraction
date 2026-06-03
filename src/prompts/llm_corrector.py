import os
import json
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prompts.prompt_templates import get_prompt_for_error

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def correct_table_with_llm(df, error_type):
    print(f"\n[LLM] Sending table to GPT-4 for {error_type} correction...")

    prompt = get_prompt_for_error(df, error_type)

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )

        raw_response = response.choices[0].message.content.strip()

        # Strip markdown code blocks if present
        if raw_response.startswith("```"):
            raw_response = raw_response.split("```")[1]
            if raw_response.startswith("json"):
                raw_response = raw_response[4:]

        fixed_data = json.loads(raw_response)

        headers = fixed_data["headers"]
        rows = fixed_data["rows"]

        # Fix column mismatch — pad or trim each row to match headers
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
        print(f"[LLM] Correction notes: {notes}")

        return fixed_df, notes

    except json.JSONDecodeError as e:
        print(f"[LLM] Failed to parse JSON: {e}")
        return None, "correction failed"

    except Exception as e:
        print(f"[LLM] Error: {e}")
        return None, "api error"

if __name__ == "__main__":
    print("="*50)
    print("GPT-4 INTEGRATION - TEST RUN")
    print("="*50)

    structural_table = pd.DataFrame([
        ['Cycle Name', 'KI', None, None],
        [None, None, 'Eliminate Stops', 'Decreased Idle'],
        ['2012_2', '3.30', '29.2%', '17.4%'],
        ['2145_1', '0.68', '9.5%', '2.7%']
    ])

    print("\nORIGINAL BROKEN TABLE:")
    print(structural_table)

    fixed_df, notes = correct_table_with_llm(structural_table, 'structural')

    print("\nFIXED TABLE:")
    print(fixed_df)
    print(f"\nNotes: {notes}")
