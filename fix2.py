import pathlib

src = pathlib.Path('dashboard/app.py').read_text(encoding='utf-8')

old = '''        table_display.columns = [
            "Player", "Archetype", "Fit", "PTS", "AST",
            "REB", "STL", "BLK", "TS%", "USG%", "PIE"
        ]'''

new = '''        table_display.columns = [
            "Player", "Archetype", "Fit", "PTS", "AST",
            "REB", "TS%", "USG%", "PIE"
        ]'''

if old in src:
    src = src.replace(old, new)
    print("Fixed column names")
else:
    print("Pattern not found - checking...")
    idx = src.find('table_display.columns')
    print(src[idx:idx+200])

pathlib.Path('dashboard/app.py').write_text(src, encoding='utf-8')
print("Done")
