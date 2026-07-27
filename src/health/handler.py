import json
from src.utils.db import get_db

def handler(event, context):
    try:
        # Test DB connection
        db = get_db()
        # Ping the database
        db.command('ping')
        
        return {
            "statusCode": 200,
            "body": json.dumps({
                "message": "Healthy",
                "database": "Connected"
            })
        }
    except Exception as e:
        print(f"Health check failed: {str(e)}")
        return {
            "statusCode": 500,
            "body": json.dumps({
                "message": "Unhealthy",
                "error": str(e)
            })
        }
