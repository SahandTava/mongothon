import re
import json
from typing import List, Dict, Optional, Generator
from dataclasses import dataclass
from enum import Enum
import openai  # or any other API client
### THIS IS a working simulation of the vLLM and GPT-OSS 120B templates allowing use via chat.completions api when jinja2 template or custom grammar can not be provided
### BUT this extremely inefficient as it just throws away the tokens generated after the cut-off point but does not stop generation
### DO NOT USE IN PRODUCTION!!!!
class GenerationState(Enum):
    NORMAL = "normal"
    THINKING = "thinking"
    LIST = "list"

@dataclass
class GenerationContext:
    messages: List[Dict[str, str]]
    current_response: str = ""
    thinking_content: str = ""
    state: GenerationState = GenerationState.NORMAL
    list_depth: int = 0
    max_thinking_iterations: int = 3
    thinking_iterations: int = 0

class InterleaveThinkingProcessor:
    """
    Processor that intercepts list patterns and restarts generation with thinking blocks.
    Works with any hosted LLM API (OpenAI, Anthropic, etc.)
    """
    
    def __init__(self, api_client, model_name: str = "gpt-4"):
        self.client = api_client
        self.model_name = model_name
        
        # List detection patterns
        self.list_patterns = [
            (r'^[A-Z]\.\s', 'alphabetic'),      # A. B. C.
            (r'^\d+\.\s', 'numeric'),           # 1. 2. 3.
            (r'^[a-z]\)\s', 'lower_paren'),     # a) b) c)
            (r'^[-•*]\s', 'bullet'),            # - • *
            (r'^\s+[A-Z]\.\s', 'indented_alpha'),  # Indented lists
            (r'^\s+\d+\.\s', 'indented_numeric'),
        ]
        
        # Thinking prompts for different list types
        self.thinking_prompts = {
            'alphabetic': "I need to organize this into lettered points. Let me think through the structure:",
            'numeric': "I should present this as a numbered list. Let me organize my thoughts:",
            'bullet': "Let me structure this with bullet points. Organizing the key ideas:",
            'default': "I'm about to present a structured list. Let me think through this systematically:"
        }
    
    def detect_list_start(self, text: str) -> Optional[tuple]:
        """Detect if text starts with a list pattern"""
        for pattern, list_type in self.list_patterns:
            if re.match(pattern, text):
                return (pattern, list_type)
        return None
    
    def stream_with_interleaved_thinking(
        self, 
        messages: List[Dict[str, str]], 
        **kwargs
    ) -> Generator[str, None, None]:
        """
        Main entry point - streams response with thinking blocks injected before lists
        """
        context = GenerationContext(messages=messages.copy())
        
        # Start initial generation
        for chunk in self._generate_with_interruption(context, **kwargs):
            yield chunk
    
    def _generate_with_interruption(
        self, 
        context: GenerationContext,
        **kwargs
    ) -> Generator[str, None, None]:
        """
        Generate text, interrupting when lists are detected
        """
        buffer = ""
        line_buffer = ""
        
        # Make API call with streaming
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=context.messages,
            stream=True,
            **kwargs
        )
        
        for chunk in response:
            if hasattr(chunk.choices[0].delta, 'content'):
                chunk_text = chunk.choices[0].delta.content or ""
            else:
                continue
            
            buffer += chunk_text
            line_buffer += chunk_text
            
            # Check for newline to process complete lines
            if '\n' in line_buffer:
                lines = line_buffer.split('\n')
                
                for i, line in enumerate(lines[:-1]):  # Process complete lines
                    # Check if this line starts a list
                    list_match = self.detect_list_start(line.strip())
                    
                    if list_match and context.state == GenerationState.NORMAL:
                        # STOP! We detected a list starting
                        
                        # Yield everything before the list
                        yield context.current_response
                        
                        # Don't yield the list item itself yet
                        # Instead, inject thinking and restart
                        _, list_type = list_match
                        
                        # Create thinking block
                        thinking_block = self._generate_thinking(
                            context, 
                            list_type,
                            line.strip()  # The list item that triggered this
                        )
                        
                        # Yield the thinking block
                        yield f"\n<thinking>\n{thinking_block}\n</thinking>\n\n"
                        
                        # Now restart generation with context including the thinking
                        context.current_response = ""
                        context.state = GenerationState.LIST
                        
                        # Update messages with what we have so far
                        partial_response = buffer[:buffer.find(line)]
                        new_assistant_msg = {
                            "role": "assistant",
                            "content": f"{partial_response}<thinking>\n{thinking_block}\n</thinking>\n\nNow I'll present this as a structured list:\n\n"
                        }
                        
                        # Create new message history
                        new_messages = context.messages[:-1] if context.messages[-1]["role"] == "assistant" else context.messages
                        new_messages.append(new_assistant_msg)
                        
                        # Add continuation prompt
                        new_messages.append({
                            "role": "user",
                            "content": "Continue with your list starting with the first item:"
                        })
                        
                        # Restart generation from this point
                        context.messages = new_messages
                        for continuation in self._generate_continuation(context, **kwargs):
                            yield continuation
                        return  # Exit this generation
                    
                    # Normal line, just accumulate
                    context.current_response += line + '\n'
                
                # Keep the incomplete line in buffer
                line_buffer = lines[-1]
            
            # For non-list content, yield immediately
            if context.state == GenerationState.NORMAL:
                yield chunk_text
    
    def _generate_thinking(
        self, 
        context: GenerationContext, 
        list_type: str,
        first_item: str
    ) -> str:
        """
        Generate thinking content for the upcoming list
        """
        thinking_prompt = self.thinking_prompts.get(list_type, self.thinking_prompts['default'])
        
        # Create a message asking for thinking about the list
        thinking_messages = context.messages.copy()
        thinking_messages.append({
            "role": "user",
            "content": f"Before presenting the list starting with '{first_item}', provide your thinking process. {thinking_prompt} (Keep it concise, 2-3 sentences)"
        })
        
        # Generate thinking content (non-streaming for simplicity)
        thinking_response = self.client.chat.completions.create(
            model=self.model_name,
            messages=thinking_messages,
            max_tokens=150,
            temperature=0.7
        )
        
        return thinking_response.choices[0].message.content
    
    def _generate_continuation(
        self, 
        context: GenerationContext,
        **kwargs
    ) -> Generator[str, None, None]:
        """
        Continue generation after thinking block
        """
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=context.messages,
            stream=True,
            **kwargs
        )
        
        for chunk in response:
            if hasattr(chunk.choices[0].delta, 'content'):
                chunk_text = chunk.choices[0].delta.content or ""
                yield chunk_text

# ============= USAGE EXAMPLES =============

def example_openai():
    """Example using OpenAI API"""
    from openai import OpenAI
    
    client = OpenAI(api_key="your-key")
    processor = InterleaveThinkingProcessor(client, "gpt-4")
    
    messages = [
        {"role": "user", "content": "What are the main benefits of regular exercise?"}
    ]
    
    print("Response with interleaved thinking:\n")
    for chunk in processor.stream_with_interleaved_thinking(messages):
        print(chunk, end="", flush=True)

def example_anthropic():
    """Example using Anthropic API"""
    from anthropic import Anthropic
    
    # Wrapper to make Anthropic API compatible
    class AnthropicWrapper:
        def __init__(self, client):
            self.client = client
            self.chat = self
            self.completions = self
            
        def create(self, model, messages, stream=True, **kwargs):
            # Convert to Anthropic format
            return self.client.messages.create(
                model=model,
                messages=messages,
                stream=stream,
                max_tokens=kwargs.get('max_tokens', 1000)
            )
    
    client = Anthropic(api_key="your-key")
    wrapped_client = AnthropicWrapper(client)
    processor = InterleaveThinkingProcessor(wrapped_client, "claude-3-sonnet")
    
    messages = [
        {"role": "user", "content": "Explain the steps to bake a cake"}
    ]
    
    for chunk in processor.stream_with_interleaved_thinking(messages):
        print(chunk, end="", flush=True)

def example_local_api():
    """Example using local model API (vLLM, Ollama, etc.)"""
    import requests
    
    class LocalAPIClient:
        def __init__(self, base_url="http://localhost:8000"):
            self.base_url = base_url
            self.chat = self
            self.completions = self
        
        def create(self, model, messages, stream=True, **kwargs):
            # Implement streaming for local API
            response = requests.post(
                f"{self.base_url}/v1/chat/completions",
                json={
                    "model": model,
                    "messages": messages,
                    "stream": stream,
                    **kwargs
                },
                stream=stream
            )
            
            if stream:
                for line in response.iter_lines():
                    if line:
                        yield json.loads(line.decode('utf-8').replace('data: ', ''))
            else:
                return response.json()
    
    client = LocalAPIClient()
    processor = InterleaveThinkingProcessor(client, "local-model")
    
    messages = [
        {"role": "user", "content": "What are the key features of Python?"}
    ]
    
    for chunk in processor.stream_with_interleaved_thinking(messages):
        print(chunk, end="", flush=True)

# ============= SIMPLER BATCH VERSION =============

class SimpleBatchThinkingProcessor:
    """
    Simpler non-streaming version for batch processing
    """
    
    def __init__(self, api_client, model_name: str):
        self.client = api_client
        self.model_name = model_name
        self.list_pattern = re.compile(r'^([A-Z]\.|[0-9]+\.|\s*[-•*])\s')
    
    def process_with_thinking(self, messages: List[Dict[str, str]]) -> str:
        """
        Generate response, detect lists, and re-generate with thinking
        """
        # First generation
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=1000
        )
        
        initial_response = response.choices[0].message.content
        lines = initial_response.split('\n')
        
        # Find first list occurrence
        list_start_idx = None
        for i, line in enumerate(lines):
            if self.list_pattern.match(line.strip()):
                list_start_idx = i
                break
        
        if list_start_idx is None:
            # No list found, return as-is
            return initial_response
        
        # Split response at list
        before_list = '\n'.join(lines[:list_start_idx])
        
        # Generate thinking
        thinking_messages = messages + [
            {"role": "assistant", "content": before_list},
            {"role": "user", "content": "Now provide your thinking process before continuing with the list (2-3 sentences):"}
        ]
        
        thinking_response = self.client.chat.completions.create(
            model=self.model_name,
            messages=thinking_messages,
            max_tokens=150
        )
        
        thinking = thinking_response.choices[0].message.content
        
        # Generate final response with thinking embedded
        final_messages = messages + [
            {"role": "assistant", "content": f"{before_list}\n\n<thinking>\n{thinking}\n</thinking>\n\nNow presenting the structured list:"},
            {"role": "user", "content": "Continue with your list:"}
        ]
        
        final_response = self.client.chat.completions.create(
            model=self.model_name,
            messages=final_messages,
            max_tokens=800
        )
        
        return f"{before_list}\n\n<thinking>\n{thinking}\n</thinking>\n\n{final_response.choices[0].message.content}"

if __name__ == "__main__":
    # Run example
    example_openai()
