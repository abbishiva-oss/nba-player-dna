import sqlite3 
conn = sqlite3.connect('database/nba.db') 
names = {0:'Playmaking Guard',1:'Two-Way Defender',2:'3-and-D Role Player',3:'Rim Anchor',4:'Perimeter Reserve',5:'Playmaking Star',6:'Scoring Wing',7:'Versatile Big'} 
for cid, name in names.items(): 
    conn.execute('UPDATE archetypes SET archetype_name=? WHERE cluster_id=?',(name,cid)) 
    conn.execute('UPDATE player_archetypes SET archetype_name=? WHERE cluster_id=?',(name,cid)) 
conn.commit() 
conn.close() 
print('done') 
