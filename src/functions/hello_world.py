import json

def lambda_handler(event, context):
    """
    Simple Hello World AWS Lambda function.
    Returns a JSON response with greeting text.
    """
    return {
        "statusCode": 200,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps({"message": "Hello, world!"})
    }
