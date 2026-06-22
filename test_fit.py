
import sys
sys.path.insert(0, '.')
print("Testing fit_score...")
from ml.fit_score import compute_fit, get_all_teams, LATEST_SEASON
print("LATEST_SEASON:", LATEST_SEASON)
teams = get_all_teams()
print("Teams cols:", teams.columns.tolist())
print("First team:", teams.iloc[0].tolist())
result = compute_fit('BOS', min_mpg=7.0, min_gp=20, top_n=3)
print("Roster rows:", len(result['roster']))
print("Ranked rows:", len(result['ranked']))
if not result['roster'].empty:
    print(result['roster'][['full_name','pts']].head(3).to_string())
else:
    print("ROSTER EMPTY - something wrong")
