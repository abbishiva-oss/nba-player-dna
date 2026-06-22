import pathlib

src = pathlib.Path('dashboard/app.py').read_text(encoding='utf-8')

# Find and print the exact lines around line 1193-1200 for diagnosis
lines = src.splitlines()
print("Lines 1188-1205:")
for i, line in enumerate(lines[1187:1205], start=1188):
    print(f"{i}: {line}")
