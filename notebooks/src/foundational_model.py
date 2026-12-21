from typing import Union, overload

from langchain.agents import create_agent
from langchain.chat_models import BaseChatModel, init_chat_model
from langchain.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph

from messages import MultiModalHumanMessage 

class FoundationalModel(BaseChatModel):

    def __init__(self, name, bases, dict, /, **kwds):
        super().__init__(name, bases, dict, **kwds)

    @classmethod
    def from_name(cls, model_name):
        return init_chat_model(model=model_name, use_responses_api=True)


class Agent:

    def __init__(self, agent: Union[str, CompiledStateGraph]):
        self.agt = agent

    @classmethod
    def from_name(cls, name, **kwargs):
        agent = create_agent(model=name, **kwargs)

        return cls(agent)

    @overload
    def ask(self, prompt: str, image: None = None):
        ...

    @overload
    def ask(self, prompt: str, image: bytes):
        ...

    async def ask(self, prompt: str, image=None):

        message = MultiModalHumanMessage()
        message.upload_text(prompt)
        
        if image is not None:
            message.upload_image(image)

        response = await self.agt.ainvoke(
                    {"messages": [message.message]},
                    config = {"configurable": {"thread_id": "1"}}
                )
        
        return response