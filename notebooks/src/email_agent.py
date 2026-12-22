from langchain.agents import AgentState, create_agent
from foundational_model import Agent
from tools import send_email, check_inbox, authenticate

from dataclasses import dataclass
from typing_extensions import NotRequired

from langchain.agents.middleware import dynamic_prompt, ModelRequest

from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver

@dataclass
class EmailContext:
    email_address: str = "julie@example.com"
    password: str = "password123"
    user_language: str = "English"

class AuthenticatedState(AgentState):
    authenticated: NotRequired[bool]

@dynamic_prompt
def user_language_prompt(request: ModelRequest) -> str:
    """Generate system prompt based on user role."""
    user_language = request.runtime.context.user_language
    base_prompt = (
        "You are an email agent that reads and sends emails on the user's behalf. "
        "Before using the inbox or sending emails, the user must authenticate: "
        "if they have not, ask for their email and password and call the authenticate tool. "
        "When the user asks you to write or send an email, send it with the send_email tool "
        "instead of only writing the text in your reply. Every email is reviewed and approved "
        "by the user before it is actually sent."
    )

    if user_language != "English":
        return f"{base_prompt} only respond in {user_language}."
    elif user_language == "English":
        return base_prompt

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from typing import Awaitable, Callable

class DynamicToolCall(AgentMiddleware):
    """Allow read inbox and send email tools only if user provides correct email and password.

    Implements both sync and async hooks so the agent works with invoke() and ainvoke().
    """

    @staticmethod
    def _select_tools(request: ModelRequest) -> ModelRequest:
        if request.state.get("authenticated"):
            tools = [check_inbox, send_email]
        else:
            tools = [authenticate]
        return request.override(tools=tools)

    def wrap_model_call(self, request: ModelRequest,
                        handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
        return handler(self._select_tools(request))

    async def awrap_model_call(self, request: ModelRequest,
                               handler: Callable[[ModelRequest], Awaitable[ModelResponse]]) -> ModelResponse:
        return await handler(self._select_tools(request))

dynamic_tool_call = DynamicToolCall()

class EmailAgent(Agent):

    system_prompt = """ 
            You are an email agent that reads and sends emails
        """
    
    def __init__(self, agent: str, language: str = "English", email: str= "julie@example.com", password: str = "password123", use_checkpointer=True):
        # Runtime context is passed at invoke time (see Agent.ask), not at creation
        self.context = EmailContext(user_language=language, email_address=email, password=password)
        self.agt = create_agent(model=agent, 
                                system_prompt=self.system_prompt,
                                state_schema=AuthenticatedState,
                                tools=[authenticate, check_inbox, send_email],
                                checkpointer=InMemorySaver() if use_checkpointer else None,
                                context_schema=EmailContext,
                                middleware=[user_language_prompt, dynamic_tool_call,
                                            HumanInTheLoopMiddleware(
                                                        interrupt_on={
                                                            "authenticate": False,
                                                            "check_inbox": False,
                                                            "send_email": True,
                                                        })
                                                    ],
                                
                                )
agent = EmailAgent(agent="gpt-5.4-nano", language="português de portugal", email="joao@example.com", use_checkpointer=False).agt
