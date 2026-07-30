import json
import asyncio
from src.utils.yukti.llm.workflow import WorkflowRunner

# Initialize the workflow runner outside the handler so it can be reused across lambda invocations
runner = WorkflowRunner()

def lambda_handler(event, context):
    """
    Lambda handler for chatting with the agent.
    Expected event payload:
    {
        "message": "Hello, how are you?"
    }
    """
    try:
        # Extract the user message from the event
        body = event.get('body', '{}')
        if isinstance(body, str):
            body = json.loads(body)
            
        message = body.get('message') or event.get('message')
        
        if not message:
            return {
                'statusCode': 400,
                'body': json.dumps({'error': 'Missing "message" in request.'})
            }

        # The runner.run_workflow is an async function, we run it using asyncio.run
        # We pass stream=False since standard API Gateway Lambda integration does not support streaming out of the box
        async def process_chat():
            return await runner.run_workflow(
                workflow_name="general_chat",
                variables={"message": message},
                stream=False
            )
            
        response = asyncio.run(process_chat())
        
        return {
            'statusCode': 200,
            'body': json.dumps({'response': response})
        }
        
    except Exception as e:
        print(f"Error processing chat request: {e}")
        return {
            'statusCode': 500,
            'body': json.dumps({'error': str(e)})
        }