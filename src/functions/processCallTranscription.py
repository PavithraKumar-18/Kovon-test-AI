import json
from bson import ObjectId
import re
from src.utils.db import get_db

def handler(event, context):
    print("Received event for processCallTranscription:")
    print(json.dumps(event))
    
    doc_id_str = event.get('_id')
    if not doc_id_str:
        return {"statusCode": 400, "body": json.dumps({"message": "No _id provided"})}
        
    try:
        if isinstance(doc_id_str, dict) and '$oid' in doc_id_str:
            doc_id = ObjectId(doc_id_str['$oid'])
        else:
            doc_id = ObjectId(doc_id_str)
    except Exception as e:
        return {"statusCode": 400, "body": json.dumps({"message": "Invalid _id format"})}

    db = get_db()
    temp_responses_col = db['voiceagenttempresponses']
    users_col = db['users']
    
    doc = temp_responses_col.find_one({"_id": doc_id})
    if not doc:
        return {"statusCode": 404, "body": json.dumps({"message": "Document not found"})}
        
    flow = doc.get('flow')
    transcript = doc.get('postCallFormattedTranscript', '')
    
    if flow in ['F2', 'F3'] and transcript.strip() != "":
        phone_number = doc.get('phoneNumber')
        if not phone_number:
            return {"statusCode": 400, "body": json.dumps({"message": "No phoneNumber in document"})}
            
        # Search via regex inside users collection
        user = users_col.find_one({"phoneNumber": {"$regex": phone_number}})
        
        if user:
            update_data = {}
            if 'skills' in doc:
                update_data['skills'] = doc['skills']
            if 'name' in doc:
                update_data['name'] = doc['name']
            if 'yearsOfExp' in doc:
                update_data['yearsOfExp'] = doc['yearsOfExp']
                
            if update_data:
                users_col.update_one({"_id": user['_id']}, {"$set": update_data})
                print(f"Updated user {user['_id']} with {update_data}")
            else:
                print(f"No relevant fields (skills, name, yearsOfExp) to update for user {user['_id']}")
        else:
            print(f"User with phone number matching {phone_number} not found")
            
    else:
        print(f"Document flow ({flow}) or transcript criteria not met.")
    
    return {
        "statusCode": 200,
        "body": json.dumps({
            "message": "Transcription processed successfully",
            "callId": doc.get('phoneNumber')
        })
    }
