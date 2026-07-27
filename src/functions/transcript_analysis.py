import json
import asyncio
from src.yukti.llm.workflow import WorkflowRunner

# Initialize the workflow runner outside the handler so it can be reused across lambda invocations
runner = WorkflowRunner()

def lambda_handler(event, context):
    """
    Lambda handler for analyzing a transcript.
    Expected event payload:
    {
        "transcript": "..."
    }
    """
    try:
        # Extract the transcript from the event
        body = event.get('body', '{}')
        if isinstance(body, str):
            body = json.loads(body)
            
        transcript = body.get('transcript') or event.get('transcript')
        
        if not transcript:
            return {
                'statusCode': 400,
                'body': json.dumps({'error': 'Missing "transcript" in request.'})
            }

        async def process_transcript():
            return await runner.run_workflow(
                workflow_name="transcript_analyzer",
                variables={"transcript": transcript},
                stream=False
            )
            
        response = asyncio.run(process_transcript())
        
        # Parse the JSON response returned by the model
        try:
            parsed_response = json.loads(response)
        except json.JSONDecodeError:
            # Fallback if the model didn't return valid JSON
            parsed_response = response

        return {
            'statusCode': 200,
            'body': json.dumps({'response': parsed_response})
        }
        
    except Exception as e:
        print(f"Error processing transcript analysis request: {e}")
        return {
            'statusCode': 500,
            'body': json.dumps({'error': str(e)})
        }
