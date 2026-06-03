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
    """
    Sends a broken table to GPT-4 and returns the fixed version.
    
    Input:
    - df: broken table as pandas DataFrame
    - error_type: 'structural', 'completeness', or 'semantic'
    
    Output:
    - fixed table as pandas DataFrame
    - correction notes from GPT-4
    """
    print(f"\n[LLM] Sending table to GPT-4 for {error_type} correction...")
    
    prompt = get_prompt_for_error(df, error_type)
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        
        raw_response = response.choices[0].message.content.strip()
        print(f"[LLM] Response received")
        
        # Parse JSON response
        fixed_data = json.loads(raw_response)
        
        # Convert back to DataFrame
        headers = fixed_data["headers"]
        rows = fixed_data["rows"]
        fixed_df = pd.DataFrame(rows, columns=headers)
        
        notes = fixed_data.get("correction_notes", "No notes provided")
        print(f"[LLM] Correction notes: {notes}")
        
        return fixed_df, notes
    
    except json.JSONDecodeError as e:
        print(f"[LLM] Failed to parse response as JSON: {e}")
        return df, "correction failed"
    
    except Exception as e:
        print(f"[LLM] API error: {e}")
        return df, "api error"

if __name__ == "__main__":
    print("="*50)
    print("GPT-4 INTEGRATION - TEST RUN")
    print("="*50)

    # Test with structural error table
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

    print("\n" + "="*50)
    print("GPT-4 INTEGRATION TEST COMPLETE")
    print("="*50)
