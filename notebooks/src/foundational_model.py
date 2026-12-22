from typing import Union, overload

from langchain.agents import create_agent
from langchain.chat_models import BaseChatModel, init_chat_model
from langchain.messages import HumanMessage
from langgraph.graph.state import Command, CompiledStateGraph

from messages import MultiModalHumanMessage 

class FoundationalModel(BaseChatModel):

    def __init__(self, name, bases, dict, /, **kwds):
        super().__init__(name, bases, dict, **kwds)

    @classmethod
    def from_name(cls, model_name):
        return init_chat_model(model=model_name, use_responses_api=True)


class Agent:

    # Runtime context passed to the agent on every call (e.g. a dataclass
    # instance matching the agent's context_schema). None if unused.
    context = None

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
                    config = {"configurable": {"thread_id": "1"}},
                    context=self.context,
                )
        
        return response

    def accept(self):
        response = self.agt.invoke(
            Command( 
                resume={"decisions": [{"type": "approve"}]}
            ), 
            config={"configurable": {"thread_id": "1"}}, # Same thread ID to resume the paused conversation
            context=self.context,
        )

        return response

    def reject(self, message):
        return self.agt.invoke(
            Command(        
                resume={
                    "decisions": [
                        {
                            "type": "reject",
                            # An explanation of why the request was rejected
                            "message": message
                        }
                    ]
                }
            ), 
            config={"configurable": {"thread_id": "1"}}, # Same thread ID to resume the paused conversation
            context=self.context,
            )

    def edit(self, body):
        """Approve the pending tool call, replacing only its body; keep its name and other args."""
        config = {"configurable": {"thread_id": "1"}}
        state = self.agt.get_state(config)
        if not state.interrupts:
            raise RuntimeError("There is no pending action to edit.")
        pending = state.interrupts[0].value["action_requests"][0]

        response = self.agt.invoke(
            Command(
                resume={
                    "decisions": [
                        {
                            "type": "edit",
                            "edited_action": {
                                "name": pending["name"],
                                "args": {**pending["args"], "body": body},
                            },
                        }
                    ]
                }
            ),
            config=config, # Same thread ID to resume the paused conversation
            context=self.context,
        )
        return response
