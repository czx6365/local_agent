def multiply(a: float, b: float) -> float:
    return a * b


def add(a: float, b: float) -> float:
    return a+b

MULTIPLY_SCHEMA = {
    "type": "function",
    "function": {
        "name": "multiply",
        "description": "计算两个数字的乘积",
        "parameters": {
            "type": "object",
            "properties": {
                "a": {
                    "type": "number",
                    "description": "第一个数字"
                },
                "b": {
                    "type": "number",
                    "description": "第二个数字"
                }
            },
            "required": ["a", "b"],
            "additionalProperties": False
        }
    }
}
ADD_SCHEMA = {
    "type": "function",
    "function": {
        "name": "add",
        "description": "计算两个数字的和",
        "parameters": {
            "type": "object",
            "properties": {
                "a": {
                    "type": "number",
                    "description": "第一个数字"
                },
                "b": {
                    "type": "number",
                    "description": "第二个数字"
                }
            },
            "required": ["a", "b"],
            "additionalProperties": False
        }
    }
}
SEARCH_KNOWLEDGE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_knowledge",
        "description": (
            "查询企业内部知识库，包括员工制度、"
            "报销标准、请假政策等信息。"
            "需要查询公司内部事实时使用该工具。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "需要检索的问题或关键词",
                    "minLength": 1
                }
            },
            "required": ["query"],
            "additionalProperties": False
        }
    }
}
#list[dict] 使用对象：LLM
TOOLS = [
    MULTIPLY_SCHEMA,
    ADD_SCHEMA
]

#dict[str, Callable]	Python Runtime
TOOL_REGISTRY = {
    "multiply": multiply,
    "add": add
}