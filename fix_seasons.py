SEASONS    = [2024, 2025, 2026] 
SEASON_MAP = {2024: "2023-24", 2025: "2024-25", 2026: "2025-26"} 
import pathlib 
src = pathlib.Path('load_kaggle_data.py').read_text(encoding='utf-8') 
src = src.replace('[2022, 2023, 2024]', '[2024, 2025, 2026]') 
src = src.replace('2022: "2021-22", 2023: "2022-23", 2024: "2023-24"', '2024: "2023-24", 2025: "2024-25", 2026: "2025-26"') 
pathlib.Path('load_kaggle_data.py').write_text(src, encoding='utf-8') 
print('done') 
