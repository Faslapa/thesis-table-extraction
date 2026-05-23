import pandas as pd
import json

def table_to_json_string(df):
    """
    Convert a pandas DataFrame to a clean JSON string.
    This is the input format we send to GPT-4.
    
    Why JSON? 
    - It's structured and explicit
    - GPT-4 understands JSON well
    - Easy to parse the response back into a DataFrame
    
    Example output:
    {
        "headers": ["Name", "Age", "City"],
        "rows": [["John", "25", "Berlin"], ["Sara", "30", "Munich"]]
    }
    """
    headers = df.columns.tolist()
    rows = df.values.tolist()
    
    # Convert None/NaN to empty string for cleaner JSON
    clean_rows = []
    for row in rows:
        clean_row = ['' if pd.isna(val) or val is None 
                     else str(val) for val in row]
        clean_rows.append(clean_row)
    
    table_json = {
        "headers": [str(h) for h in headers],
        "rows": clean_rows
    }
    return json.dumps(table_json, indent=2)

def get_structural_prompt(df):
    """
    Prompt for STRUCTURAL errors.
    Used when: rows and columns are misaligned, merged cells broken,
    headers split across multiple rows.
    
    What we ask GPT-4 to do:
    - Identify correct number of columns
    - Merge split headers back into one row
    - Realign all data rows
    - NOT add or remove any data
    """
    table_str = table_to_json_string(df)
    
    prompt = f"""You are a table repair expert. The following table was extracted from a PDF document using automated tools and has STRUCTURAL ERRORS.

Structural errors include:
- Headers split across multiple rows
- Misaligned rows and columns  
- Merged cells that were incorrectly separated

BROKEN TABLE:
{table_str}

YOUR TASK:
1. Identify the correct column headers from the data context
2. Merge any split headers back into a single header row
3. Realign all data rows to match the correct column structure
4. Do NOT add any data that is not already present
5. Do NOT remove any existing data values

Return ONLY a valid JSON object in this exact format, nothing else:
{{
  "headers": ["header1", "header2", "header3"],
  "rows": [
    ["value1", "value2", "value3"],
    ["value1", "value2", "value3"]
  ],
  "correction_notes": "Brief explanation of what you fixed"
}}"""
    
    return prompt

def get_completeness_prompt(df):
    """
    Prompt for COMPLETENESS errors.
    Used when: cells have missing values, NaN entries, empty cells
    where data should exist.
    
    What we ask GPT-4 to do:
    - Identify which cells are genuinely empty vs extraction failures
    - Infer missing values from surrounding context if possible
    - Mark as NULL if value cannot be inferred
    - NOT fabricate data
    """
    table_str = table_to_json_string(df)
    
    prompt = f"""You are a table repair expert. The following table was extracted from a PDF document using automated tools and has COMPLETENESS ERRORS.

Completeness errors include:
- Missing cell values shown as empty strings
- Cells where data exists in the original but was not extracted
- Partially extracted values

BROKEN TABLE:
{table_str}

YOUR TASK:
1. Identify cells that appear to have missing data (empty strings where values should exist)
2. Use the surrounding context and pattern of the table to infer missing values where possible
3. If a missing value cannot be confidently inferred, fill it with "NULL"
4. Do NOT fabricate or guess values — only fill when confident from context
5. Keep all existing values exactly as they are

Return ONLY a valid JSON object in this exact format, nothing else:
{{
  "headers": ["header1", "header2", "header3"],
  "rows": [
    ["value1", "value2", "value3"],
    ["value1", "value2", "value3"]
  ],
  "correction_notes": "Brief explanation of what you filled and why"
}}"""
    
    return prompt

def get_semantic_prompt(df):
    """
    Prompt for SEMANTIC errors.
    Used when: column headers are generic, wrong, missing or meaningless.
    The data itself is correct but the labels are broken.
    
    What we ask GPT-4 to do:
    - Infer correct headers from the data values
    - Normalize header names to standard format
    - Preserve ALL data rows exactly
    """
    table_str = table_to_json_string(df)
    
    prompt = f"""You are a table repair expert. The following table was extracted from a PDF document using automated tools and has SEMANTIC ERRORS.

Semantic errors include:
- Column headers are generic numbers (0, 1, 2) instead of meaningful names
- Column headers are missing or were not extracted
- Headers do not match the data they describe

BROKEN TABLE:
{table_str}

YOUR TASK:
1. Analyze the data values in each column to understand what they represent
2. Assign meaningful, descriptive column headers based on the data content
3. Normalize header format: use Title Case, no special characters
4. Preserve ALL data rows exactly as they are — do not change any values
5. Do not add or remove any rows

Return ONLY a valid JSON object in this exact format, nothing else:
{{
  "headers": ["header1", "header2", "header3"],
  "rows": [
    ["value1", "value2", "value3"],
    ["value1", "value2", "value3"]
  ],
  "correction_notes": "Brief explanation of what headers you assigned and why"
}}"""
    
    return prompt

def get_prompt_for_error(df, error_type):
    """
    Main function — selects the right prompt based on error type.
    This is the function the routing layer will call.
    
    Input:
    - df: the broken table as a pandas DataFrame
    - error_type: 'structural', 'completeness', or 'semantic'
    
    Output:
    - the correct prompt string ready to send to GPT-4
    """
    if error_type == 'structural':
        return get_structural_prompt(df)
    elif error_type == 'completeness':
        return get_completeness_prompt(df)
    elif error_type == 'semantic':
        return get_semantic_prompt(df)
    else:
        return get_completeness_prompt(df)  # default fallback

if __name__ == "__main__":
    print("="*50)
    print("PROMPT TEMPLATES - TEST RUN")
    print("="*50)

    # Test with structural error table
    structural_table = pd.DataFrame([
        ['Cycle Name', 'KI', None, None],
        [None, None, 'Eliminate Stops', 'Decreased Idle'],
        ['2012_2', '3.30', '29.2%', '17.4%'],
        ['2145_1', '0.68', '9.5%', '2.7%']
    ])

    print("\n--- STRUCTURAL PROMPT ---")
    prompt = get_prompt_for_error(structural_table, 'structural')
    print(prompt)

    print("\n--- COMPLETENESS PROMPT ---")
    incomplete_table = pd.DataFrame({
        'Name': ['John', None, 'Mike'],
        'Age': [25, None, None],
        'City': [None, 'Munich', 'Frankfurt']
    })
    prompt = get_prompt_for_error(incomplete_table, 'completeness')
    print(prompt)

    print("\n--- SEMANTIC PROMPT ---")
    semantic_table = pd.DataFrame([
        ['0', '1', '2'],
        ['2012_2', '3.30', '29.2%'],
        ['2145_1', '0.68', '9.5%']
    ])
    prompt = get_prompt_for_error(semantic_table, 'semantic')
    print(prompt)

    print("\n" + "="*50)
    print("PROMPT TEMPLATES READY")
    print("="*50)
