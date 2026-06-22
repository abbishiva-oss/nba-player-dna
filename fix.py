import pathlib 
txt = pathlib.Path('pipeline/fetch_stats.py').read_text(encoding='utf-8') 
txt = txt.replace('timeout=60,', 'timeout=120,') 
pathlib.Path('pipeline/fetch_stats.py').write_text(txt, encoding='utf-8') 
print('done') 
