import mysql.connector

def get_connection():
    try:
        conn = mysql.connector.connect(
            host="localhost",
            user="taman",
            password="Taman@2025",
            database="myproject"
        )
        print("✅ MySQL Database Connected")
        return conn
    except Exception as e:
        print("❌ Database Connection Failed:", e)
