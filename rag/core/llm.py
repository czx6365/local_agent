import os#操作系统相关功能，读取环境变量、文件路径、创建文件夹
from pathlib import Path#**优雅处理文件 / 路径**，替代老式 `os.path`，跨平台（Windows / Mac / Linux 路径写法统一）

from dotenv import load_dotenv#读取项目里的 `.env` 文件，把里面配置（密钥、接口地址）加载到系统环境变量
from openai import OpenAI #OpenAI 客户端类，用来调用大模型接口（GPT、Embedding 等）
env_path = (Path(__file__).resolve().parent.parent.parent / ".env")
load_dotenv(env_path)
class LLMClient:
    def __init__(self):
        api_key=os.getenv("LLM_API_KEY")
        base_url=os.getenv("LLM_BASE_URL")
        self.model_name=os.getenv("LLM_MODEL")
        self.client=OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=180.0
        )
    def generate(self,messages:list[dict])->str:
        response=self.client.chat.completions.create(
            model=self.model_name,
            messages=messages
        )
        content = response.choices[0].message.content 

        if not content:
            raise RuntimeError("LLM未返回文本回答")

        return content

    def generate_with_tools(self,messages:list[dict],tools:list[dict],tool_choice="auto"):
        response=self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice
        )
        return response.choices[0].message













if __name__ == "__main__":

    llm = LLMClient()

    messages = [
        {
            "role": "system",
            "content": "你是一名计算机工程师。"
        },
        {
            "role": "user",
            "content": "出差住宿能报销多少钱？"
        }
    ]

    answer = llm.generate(messages)

    print(answer)