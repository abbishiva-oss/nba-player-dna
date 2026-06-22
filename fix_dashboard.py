import pathlib

src = pathlib.Path('dashboard/app.py').read_text(encoding='utf-8')

# Fix 1: team fit table - remove stl and blk since they're not in ranked df
old_table = '''"full_name", "archetype_name", "fit_score",
        "pts", "ast", "reb", "stl", "blk", "ts_pct", "usg_pct", "pie"'''
new_table = '''"full_name", "archetype_name", "fit_score",
        "pts", "ast", "reb", "ts_pct", "usg_pct", "pie"'''

if old_table in src:
    src = src.replace(old_table, new_table)
    print("Fix 1: team fit table columns fixed")
else:
    # try alternative format
    src = src.replace(
        '"pts", "ast", "reb", "stl", "blk", "ts_pct", "usg_pct", "pie"',
        '"pts", "ast", "reb", "ts_pct", "usg_pct", "pie"'
    )
    print("Fix 1: team fit table columns fixed (alt)")

# Fix 2: trend charts - increase margins so labels don't get cut off
old_margin = 'margin=dict(l=30, r=20, t=35, b=30),'
new_margin = 'margin=dict(l=40, r=40, t=45, b=35),'
count = src.count(old_margin)
src = src.replace(old_margin, new_margin)
print(f"Fix 2: chart margins updated ({count} instances)")

# Fix 3: also fix textposition to avoid cutoff
src = src.replace(
    'textposition="top center"',
    'textposition="top right"'
)
print("Fix 3: text position adjusted")

pathlib.Path('dashboard/app.py').write_text(src, encoding='utf-8')
print("Done - restart the dashboard")
