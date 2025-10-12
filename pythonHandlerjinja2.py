from vllm import LLM, SamplingParams
import re

class ListThinkingProcessor:
    """Processor to inject thinking blocks before lists"""
    
    def __init__(self, llm):
        self.llm = llm
        self.tokenizer = llm.get_tokenizer()
        
    def apply_chat_template(self, messages):
        # Your jinja template as string
        template = """
{{ bos_token }}
{%- for message in messages -%}
{%- if message['role'] == 'user' -%}
USER: {{ message['content'] }}
{%- elif message['role'] == 'assistant' -%}
ASSISTANT: {{ message['content'] }}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
ASSISTANT:
{%- endif -%}
"""
        return self.tokenizer.apply_chat_template(
            messages, 
            chat_template=template,
            add_generation_prompt=True,
            tokenize=False
        )
    
    def process_output(self, text):
        """Post-process to inject thinking blocks"""
        lines = text.split('\n')
        result = []
        list_pattern = re.compile(r'^([A-Z]\.|[0-9]+\.|[a-z]\))\s')
        thinking_inserted = False
        
        for i, line in enumerate(lines):
            if list_pattern.match(line.strip()) and not thinking_inserted:
                # Insert thinking block before list
                result.append("<thinking>")
                result.append("Organizing my response into key points:")
                result.append("</thinking>")
                result.append("")
                thinking_inserted = True
            
            # Reset after list ends
            if thinking_inserted and line.strip() == '' and i > 0:
                thinking_inserted = False
                
            result.append(line)
            
        return '\n'.join(result)

# Usage
llm = LLM(model="gpt-oss-120b", trust_remote_code=True)
processor = ListThinkingProcessor(llm)

messages = [
    {"role": "user", "content": "What are the main benefits of exercise?"}
]

prompt = processor.apply_chat_template(messages)
sampling_params = SamplingParams(temperature=0.7, max_tokens=500)
output = llm.generate(prompt, sampling_params)
processed_output = processor.process_output(output[0].outputs[0].text)
print(processed_output)
