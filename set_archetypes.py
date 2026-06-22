import sqlite3 
conn = sqlite3.connect('database/nba.db') 
names = {0:'Bench Perimeter Player',1:'Playmaking Star',2:'Rim Anchor',3:'Two-Way Glue Guy',4:'Versatile Big',5:'Playmaking Guard',6:'3-and-D Wing',7:'Scoring Wing'} 
for cid, name in names.items(): 
    conn.execute('UPDATE archetypes SET archetype_name=? WHERE cluster_id=?',(name,cid)) 
    conn.execute('UPDATE player_archetypes SET archetype_name=? WHERE cluster_id=?',(name,cid)) 
conn.commit() 
conn.close() 
print('Archetypes updated') 
