import pandas as pd
import numpy as np

def calculate_empty_ratio(df):
    """
    Calculate what percentage of cells are empty or NaN.
    Example: if 3 out of 10 cells are empty, ratio = 0.3
    """
    total_cells = df.size  # total number of cells
    empty_cells = df.isnull().sum().sum() + (df == '').sum().sum()
    return empty_cells / total_cells if total_cells > 0 else 0

def check_structural_consistency(df):
    """
    Check if all rows have the same number of non-empty columns.
    A good table should have consistent row lengths.
    Returns True if structural error detected.
    """
    # Count non-empty values per row
    row_lengths = df.apply(lambda row: row.notna().sum(), axis=1)
    
    # If rows have very different lengths, it's a structural error
    if row_lengths.max() - row_lengths.min() > 1:
        return True
    return False

def check_header_quality(df):
    """
    Check if the first row looks like proper headers.
    Bad headers: generic numbers (0,1,2), all NaN, very short strings
    Returns True if semantic error detected.
    """
    if df.empty:
        return True
    
    first_row = df.iloc[0]
    
    # Check if headers are just numbers (0, 1, 2...)
    numeric_headers = sum(1 for val in first_row 
                         if str(val).strip().isdigit())
    if numeric_headers > len(first_row) / 2:
        return True
    
    # Check if too many headers are NaN
    nan_headers = first_row.isnull().sum()
    if nan_headers > len(first_row) / 2:
        return True
    
    return False

def classify_error(df):
    """
    Main classifier function.
    Takes a pandas DataFrame (extracted table) as input.
    Returns a dictionary with:
    - error_types: list of errors found
    - confidence_score: how clean the table is (1.0 = perfect, 0.0 = broken)
    - details: explanation of what was found
    """
    errors = []
    details = []
    penalty = 0  # we subtract from 1.0 for each error found

    # Check 1 — Empty cell ratio
    empty_ratio = calculate_empty_ratio(df)
    if empty_ratio > 0.3:
        errors.append('completeness_error')
        details.append(f'High empty cell ratio: {empty_ratio:.1%}')
        penalty += 0.4
    elif empty_ratio > 0.1:
        errors.append('completeness_error')
        details.append(f'Moderate empty cell ratio: {empty_ratio:.1%}')
        penalty += 0.2

    # Check 2 — Structural consistency
    if check_structural_consistency(df):
        errors.append('structural_error')
        details.append('Inconsistent row lengths detected')
        penalty += 0.3

    # Check 3 — Header quality
    if check_header_quality(df):
        errors.append('semantic_error')
        details.append('Poor or missing column headers detected')
        penalty += 0.3

    # Calculate confidence score
    confidence_score = max(0.0, 1.0 - penalty)

    # Determine overall status
    if not errors:
        status = 'clean'
    else:
        status = 'needs_correction'

    return {
        'status': status,
        'error_types': errors,
        'confidence_score': round(confidence_score, 2),
        'empty_ratio': round(empty_ratio, 2),
        'details': details
    }

def classify_tables(tables_dict):
    """
    Classify multiple tables at once.
    Input: dictionary of {table_name: dataframe}
    Output: dictionary of {table_name: classification_result}
    """
    results = {}
    for name, df in tables_dict.items():
        print(f"\nClassifying: {name}")
        result = classify_error(df)
        results[name] = result
        print(f"  Status: {result['status']}")
        print(f"  Errors: {result['error_types']}")
        print(f"  Confidence: {result['confidence_score']}")
        print(f"  Details: {result['details']}")
    return results

if __name__ == "__main__":
    print("="*50)
    print("ERROR CLASSIFIER - TEST RUN")
    print("="*50)

    # Test 1 — Clean table
    clean_table = pd.DataFrame({
        'Name': ['John', 'Sara', 'Mike'],
        'Age': [25, 30, 28],
        'City': ['Berlin', 'Munich', 'Frankfurt']
    })

    # Test 2 — Completeness error (missing values)
    incomplete_table = pd.DataFrame({
        'Name': ['John', None, 'Mike'],
        'Age': [25, None, None],
        'City': [None, 'Munich', 'Frankfurt']
    })

    # Test 3 — Structural error (inconsistent rows)
    structural_table = pd.DataFrame([
        ['Cycle Name', 'KI', None, None],
        [None, None, 'Eliminate Stops', 'Decreased Idle'],
        ['2012_2', '3.30', '29.2%', '17.4%'],
        ['2145_1', '0.68', '9.5%', '2.7%']
    ])

    # Test 4 — Semantic error (bad headers)
    semantic_table = pd.DataFrame([
        ['0', '1', '2'],
        ['2012_2', '3.30', '29.2%'],
        ['2145_1', '0.68', '9.5%']
    ])

    tables = {
        'clean_table': clean_table,
        'incomplete_table': incomplete_table,
        'structural_table': structural_table,
        'semantic_table': semantic_table
    }

    classify_tables(tables)

    print("\n" + "="*50)
    print("CLASSIFIER TEST COMPLETE")
    print("="*50)

def is_worth_correcting(df):
    """
    Check if a table has enough real content to be worth sending to GPT-4.
    Returns False if the table is too empty to fix.
    """
    if df is None or df.empty:
        return False
    
    total_cells = df.size
    if total_cells == 0:
        return False
    
    # Count non-empty, non-NaN cells
    non_empty = 0
    for col in df.columns:
        for val in df[col]:
            if val is not None and str(val).strip() not in ['', 'nan', 'NaN', 'NULL']:
                non_empty += 1
    
    fill_ratio = non_empty / total_cells
    
    # If less than 20% of cells have real content — not worth correcting
    if fill_ratio < 0.2:
        return False
    
    # If table is too small — not worth correcting
    if df.shape[0] < 2 or df.shape[1] < 2:
        return False
    
    return True
