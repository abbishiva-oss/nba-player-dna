import requests

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Referer": "https://www.nba.com/",
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
    "Host": "stats.nba.com",
    "Accept": "application/json, text/plain, */*",
}

url = "https://stats.nba.com/stats/leaguedashplayerstats"
params = {
    "Season": "2023-24",
    "SeasonType": "Regular Season",
    "PerMode": "PerGame",
    "MeasureType": "Base",
    "LastNGames": 0,
    "Month": 0,
    "OpponentTeamID": 0,
    "PaceAdjust": "N",
    "PlusMinus": "N",
    "Rank": "N",
    "Period": 0,
}

print("Sending request to stats.nba.com...")
try:
    r = requests.get(url, headers=headers, params=params, timeout=60)
    print("Status:", r.status_code)
    if r.status_code == 200:
        data = r.json()
        rows = data["resultSets"][0]["rowSet"]
        print("Rows returned:", len(rows))
        print("First player:", rows[0][2] if rows else "none")
    else:
        print("Response:", r.text[:200])
except Exception as e:
    print("Error:", e)
