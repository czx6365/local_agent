from dataclasses import dataclass
from typing import Callable
from jsonschema import validate


@dataclass
class Tool:
    name: str
    schema: dict
    func: Callable


class ToolRegistry:

    def __init__(self):

        self.tools: dict[str, Tool] = {}

    def register(
        self,
        schema: dict,
        func: Callable
    ) -> None:
        # 获取工具名称
        name = schema["function"]["name"]

        # 检查是否重复注册
        if name in self.tools:
            raise ValueError(f"工具已存在：{name}")

        if not callable(func):
            raise TypeError("func必须是可调用对象")

        # 创建Tool对象
        tool = Tool(
            name=name,
            schema=schema,
            func=func
        )

        # 保存工具
        self.tools[name] = tool

    def get_schemas(self) -> list[dict]:

        return [
            tool.schema
            for tool in self.tools.values()
        ]

    def execute(
        self,
        name: str,
        arguments: dict
    ):

        # 检查工具是否存在
        if name not in self.tools:
            raise ValueError(f"工具不存在：{name}")

        # 获取Tool对象
        tool = self.tools[name]

        # 获取JSON Schema参数定义
        parameters = tool.schema["function"]["parameters"]

        # 自动进行参数校验
        validate(
            instance=arguments,
            schema=parameters
        )

        # 执行实际工具
        return tool.func(**arguments)