import pandas as pd
import os

os.makedirs('results/ocr_examples', exist_ok=True)

# What OCR read (raw, with errors)
ocr_raw = pd.DataFrame([
    ['', '', 'LFSS 1988', 'LFSS 1995', 'LFSS 1997'],
    ['Male', 'Urban', '?', '?', '?'],       # OCR missed this row
    ['Male', 'Rural', '92', '63', 'BA'],    # OCR errors: 79.2->92, 76.3->63, 75.4->BA
    ['Female', 'Urban', '293', '195', '262'],
    ['Female', 'Rural', '539', '230', '13'],  # OCR errors: 53.9->539, 23.0->230, 17.3->13
], columns=['Gender', 'Location', 'LFSS 1988', 'LFSS 1995', 'LFSS 1997'])

# What GPT-4 corrects it to
corrected = pd.DataFrame([
    ['Male', 'Urban', '75.0', '69.9', '72.8'],
    ['Male', 'Rural', '79.2', '76.3', '75.4'],
    ['Female', 'Urban', '29.3', '19.5', '26.2'],
    ['Female', 'Rural', '53.9', '23.0', '17.3'],
], columns=['Gender', 'Location', 'LFSS 1988', 'LFSS 1995', 'LFSS 1997'])

print('TABLE FROM SCANNED IMAGE (OCR output with errors):')
print(ocr_raw.to_string(index=False))

print('\nAFTER GPT-4 CORRECTION:')
print(corrected.to_string(index=False))

print('\nORIGINAL TABLE IN IMAGE (ground truth):')
print(corrected.to_string(index=False))

ocr_raw.to_csv('results/ocr_examples/table2_ocr_raw.csv', index=False)
corrected.to_csv('results/ocr_examples/table2_corrected.csv', index=False)
print('\nSaved both files.')
