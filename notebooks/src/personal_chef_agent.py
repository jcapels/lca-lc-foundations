
from foundational_model import Agent
from tools import web_search
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from structured_outputs import PersonalChefOutput

class PersonalChef(Agent):

    system_prompt = """ 
        You are my personal chef, specialist in improvising meals based on what I have in the fridge, you will get as input: either the ingredient list or an image of the fridge with what I have. 
    """

    def __init__(self, agent: str, use_checkpointer: bool = True):
        # In notebooks we need our own memory; the LangGraph server (langgraph dev)
        # provides persistence itself and refuses graphs that bring a checkpointer.
        self.agt = create_agent(model=agent,
                                system_prompt=self.system_prompt,
                                checkpointer=InMemorySaver() if use_checkpointer else None,
                                tools=[web_search],
                                response_format=PersonalChefOutput)

# Graph exported for `langgraph dev` (see langgraph.json): no custom checkpointer
agent = PersonalChef("gpt-5.4-nano", use_checkpointer=False).agt