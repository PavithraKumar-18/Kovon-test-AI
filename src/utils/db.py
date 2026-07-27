import os
import certifi
from pymongo import MongoClient

# Initialize the global client
client = None

def get_db():
    global client
    if client is None:
        mongo_uri = os.environ.get('MONGO_URI')
        if not mongo_uri:
            raise Exception("MONGO_URI environment variable not set")
        
        # Connect to MongoDB. certifi.where() is used to avoid SSL issues.
        client = MongoClient(mongo_uri, tlsCAFile=certifi.where())
    
    db_name = os.environ.get('NURSE_DB_NAME')
    if not db_name:
        raise Exception("NURSE_DB_NAME environment variable not set")
        
    return client[db_name]
