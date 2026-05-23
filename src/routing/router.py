import pandas as pd
import sys
import os

# Add parent directory to path so we can import classifier
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from classifier.error_classifier import classify_error

# Confidence threshold — tables above this score skip GPT-4
CONFIDENCE_THRESHOLD = 0.85

def route_table(df, table_name="table"):
    """
    Takes a single extracted table (DataFrame) as input.
    Classifies it and decides where to route it.
    
    Returns a dictionary with:
    - route: 'clean', 'structural', 'completeness', 'semantic', 'multiple'
    - classification: full classifier output
    - action: what will happen to this table
    """
    print(f"\n[Router] Processing: {table_name}")
    
    # Step 1 — Classify the table
    classification = classify_error(df)
    confidence = classification['confidence_score']
    errors = classification['error_types']
    
    # Step 2 — Decide route based on confidence and error type
    if confidence >= CONFIDENCE_THRESHOLD:
        route = 'clean'
        action = 'Save directly to storage — no GPT-4 needed'
    
    elif len(errors) > 1:
        # Multiple errors — use the most severe one
        if 'structural_error' in errors:
            route = 'structural'
            action = 'Send to structural correction prompt'
        elif 'completeness_error' in errors:
            route = 'completeness'
            action = 'Send to completeness correction prompt'
        else:
            route = 'semantic'
            action = 'Send to semantic correction prompt'
    
    elif 'structural_error' in errors:
        route = 'structural'
        action = 'Send to structural correction prompt'
    
    elif 'completeness_error' in errors:
        route = 'completeness'
        action = 'Send to completeness correction prompt'
    
    elif 'semantic_error' in errors:
        route = 'semantic'
        action = 'Send to semantic correction prompt'
    
    else:
        route = 'clean'
        action = 'Save directly to storage — no GPT-4 needed'
    
    result = {
        'table_name': table_name,
        'route': route,
        'confidence_score': confidence,
        'errors_detected': errors,
        'action': action,
        'classification': classification
    }
    
    # Print routing decision
    print(f"  Confidence Score: {confidence}")
    print(f"  Errors Found: {errors}")
    print(f"  Route: {route.upper()}")
    print(f"  Action: {action}")
    
    return result

def route_all_tables(tables_dict):
    """
    Route multiple tables at once.
    Input: dictionary of {table_name: dataframe}
    Output: routing summary with statistics
    """
    results = {}
    stats = {
        'total': 0,
        'clean': 0,
        'structural': 0,
        'completeness': 0,
        'semantic': 0,
        'llm_calls_needed': 0,
        'llm_calls_saved': 0
    }
    
    for name, df in tables_dict.items():
        result = route_table(df, name)
        results[name] = result
        
        stats['total'] += 1
        stats[result['route']] += 1 if result['route'] in stats else 0
        
        if result['route'] == 'clean':
            stats['llm_calls_saved'] += 1
        else:
            stats['llm_calls_needed'] += 1
    
    return results, stats

if __name__ == "__main__":
    print("="*50)
    print("ROUTING LAYER - TEST RUN")
    print("="*50)

    # Same test tables as classifier
    clean_table = pd.DataFrame({
        'Name': ['John', 'Sara', 'Mike'],
        'Age': [25, 30, 28],
        'City': ['Berlin', 'Munich', 'Frankfurt']
    })

    incomplete_table = pd.DataFrame({
        'Name': ['John', None, 'Mike'],
        'Age': [25, None, None],
        'City': [None, 'Munich', 'Frankfurt']
    })

    structural_table = pd.DataFrame([
        ['Cycle Name', 'KI', None, None],
        [None, None, 'Eliminate Stops', 'Decreased Idle'],
        ['2012_2', '3.30', '29.2%', '17.4%'],
        ['2145_1', '0.68', '9.5%', '2.7%']
    ])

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

    results, stats = route_all_tables(tables)

    print("\n" + "="*50)
    print("ROUTING SUMMARY")
    print("="*50)
    print(f"Total tables processed: {stats['total']}")
    print(f"Clean tables (GPT-4 skipped): {stats['llm_calls_saved']}")
    print(f"Tables sent to GPT-4: {stats['llm_calls_needed']}")
    print(f"GPT-4 calls saved: {stats['llm_calls_saved']}/{stats['total']} = {stats['llm_calls_saved']/stats['total']*100:.0f}%")
    print("="*50)
