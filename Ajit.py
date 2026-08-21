import mysql.connector
conn = mysql.connector.connect(
    host='localhost',
    user='root'
)
cursor = conn.cursor()
cursor.execute('SELECT id, patient_id, note FROM notes')
rows = cursor.fetchall()
for row in rows:
    print(row)

cursor.close()
conn.close()
