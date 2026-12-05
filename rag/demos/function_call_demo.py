from core.llm import LLMClient
from agent.tools import TOOL_REGISTRY ,TOOLS
import json
import math 
llm=LLMClient()
messages=[
    {
    "role":"system",
    "content":"你必须使用AI工具"
},
{
"role":"user",
    "content":input("输入问题:")
}]
response=llm.generate_with_tools(messages=messages,tools=TOOLS)
if not response.tool_calls:
    print(response.content)
else:
    messages.append({
        "role":"assistant",
        "content":response.content,
        "tool_calls":[
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments
                }
                
            }
            for call in response.tool_calls
        ]
    })
    for tool_call in response.tool_calls:
        tool_name=tool_call.function.name 
        arguments = tool_call.function.arguments
        tool_call_id = tool_call.id
        args=json.loads(arguments)
        func=TOOL_REGISTRY[tool_name]
        result=func(**args)
        print("tool:",tool_name,"result:",result) #print() 的多个参数需要使用逗号分隔
        messages.append({
    "role": "tool",
    "tool_call_id": tool_call_id,
    "content": json.dumps(result, ensure_ascii=False)
})


response_tool=llm.generate(messages)
print(response_tool)

