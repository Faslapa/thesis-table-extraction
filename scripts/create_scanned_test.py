from PIL import Image, ImageDraw, ImageFont
import img2pdf

width, height = 1200, 620
img = Image.new('RGB', (width, height), color='white')
draw = ImageDraw.Draw(img)

try:
    font = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 28)
    font_header = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 32)
except:
    font = ImageFont.load_default()
    font_header = font

draw.rectangle([40, 40, 1160, 580], outline='black', width=3)

for x in [40, 340, 540, 740, 940, 1160]:
    draw.line([x, 40, x, 580], fill='black', width=2)

for y in [40, 130, 220, 310, 400, 490, 580]:
    draw.line([40, y, 1160, y], fill='black', width=2)

headers = ['Country', 'GDP (B$)', 'Population', 'Growth %', 'Rank']
x_positions = [60, 360, 560, 760, 960]
for x, header in zip(x_positions, headers):
    draw.text((x, 65), header, fill='black', font=font_header)

data = [
    ['USA', '25,000', '331M', '2.1%', '1'],
    ['China', '18,000', '1.4B', '5.2%', '2'],
    ['Germany', '4,200', '83M', '1.8%', '3'],
    ['Japan', '4,900', '125M', '0.9%', '4'],
    ['France', '2,900', '67M', '1.5%', '5'],
]

y_pos = 150
for row in data:
    for x, val in zip(x_positions, row):
        draw.text((x, y_pos), val, fill='black', font=font)
    y_pos += 90

img.save('data/raw_pdfs/scanned_table_test.png', dpi=(300, 300))
print('Image saved')

with open('data/raw_pdfs/test_scanned_real.pdf', 'wb') as f:
    f.write(img2pdf.convert('data/raw_pdfs/scanned_table_test.png'))
print('PDF saved')
