import json
import os
from typing import Dict, Any, AsyncGenerator, Union
from .router import router

class WorkflowRunner:
    def __init__(self, workflows_dir: str = None):
        if workflows_dir is None:
            # Default to yukti/workflows directory
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.workflows_dir = os.path.join(base_dir, "workflows")
        else:
            self.workflows_dir = workflows_dir

    def _get_workflow_file(self, workflow_name: str) -> str:
        # Switch case to determine the workflow JSON file
        match workflow_name:
            case "general_chat":
                return "general_chat.json"
            case "example_task":
                return "example_task.json"
            case "transcript_analyzer":
                return "transcript_analyzer.json"
            case _:
                raise ValueError(f"Unknown workflow: {workflow_name}")

    def _load_workflow(self, workflow_name: str) -> Dict[str, Any]:
        filename = self._get_workflow_file(workflow_name)
        filepath = os.path.join(self.workflows_dir, filename)
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"Failed to load workflow '{workflow_name}' from {filepath}: {e}")
            raise ValueError(f"Could not load configuration for workflow '{workflow_name}'.")

    async def run_workflow(self, workflow_name: str, variables: Dict[str, str], stream: bool = False) -> Union[str, AsyncGenerator[str, None]]:
        """
        Run a defined workflow from the separate JSON configuration files.
        """
        config = self._load_workflow(workflow_name)
        
        provider = config.get("provider", "openrouter")
        model = config.get("model", "anthropic/claude-3-haiku")
        system_prompt = config.get("system_prompt", "")
        user_prompt_template = config.get("user_prompt_template", "")
        temperature = config.get("temperature", 0.7)
        max_tokens = config.get("max_tokens", 1000)

        # Format user prompt
        try:
            user_prompt = user_prompt_template.format(**variables)
        except KeyError as e:
            raise ValueError(f"Missing required variable for workflow '{workflow_name}': {e}")

        # Construct messages
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({"role": "user", "content": user_prompt})

        # Get adapter
        adapter = router.get_adapter(provider)

        response_format = config.get("response_format")
        
        kwargs = {
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        if response_format:
            kwargs["response_format"] = response_format

        # Generate response
        return await adapter.generate(
            messages=messages,
            model=model,
            stream=stream,
            **kwargs
        )
