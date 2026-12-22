
from langchain.messages import ToolMessage
from langchain_community.utilities import SQLDatabase

from foundational_model import Agent
from tools import web_search
from langchain.agents import create_agent
from langchain.tools import ToolRuntime, tool
from mcps import kiwi

from langgraph.types import Command

from langchain.agents import AgentState

class WeddingState(AgentState):
    origin: str
    destination: str
    guest_count: str
    genre: str

class TravelAgent(Agent):
    system_prompt = """ 
    You are a travel agent. Search for flights to the desired destination wedding location.
    You are not allowed to ask any more follow up questions, you must find the best flight options based on the following criteria:
    - Price (lowest, economy class)
    - Duration (shortest)
    - Date (time of year which you believe is best for a wedding at this location)
    To make things easy, only look for one ticket, one way.
    You may need to make multiple searches to iteratively find the best options.
    You will be given no extra information, only the origin and destination. It is your job to think critically about the best options.
    If the MCP tool fails, returns malformed output, or does not give you usable flight results, try the tool again.
    Once you have found the best options, let the user know your shortlist of options.
    """ 
    
    def __init__(self, agent: str, tools: list):
        self.agt = create_agent(model=agent,
                                system_prompt=self.system_prompt,
                                tools=tools)

    @classmethod
    async def create(cls, agent: str):
        # MCP tools must be fetched asynchronously, which __init__ can't do
        tools = await kiwi.get_tools()
        return cls(agent, tools)

class VenueAgent(Agent):
    system_prompt = """ 
    You are a venue specialist. Search for venues in the desired location, and with the desired capacity.
    You are not allowed to ask any more follow up questions, you must find the best venue options based on the following criteria:
    - Price (lowest)
    - Capacity (exact match)
    - Reviews (highest)
    You may need to make multiple searches to iteratively find the best options. 
    You have a suggested limit of 12 web searches. Count every web_search call you make.
    After 12 searches, you should stop searching and summarize the best options you have
    found so far.
    """ 
    
    def __init__(self, agent: str):
        self.agt = create_agent(model=agent, 
                                system_prompt=self.system_prompt,
                                tools=[web_search])


@tool
def query_playlist_db(query: str) -> str:

    """Query the database for playlist information"""
    db = SQLDatabase.from_uri("sqlite:///resources/Chinook.db")
    try:
        return db.run(query)
    except Exception as e:
        return f"Error querying database: {e}"

class PlaylistAgent(Agent):
    system_prompt = """ 
    You are a playlist specialist. Query the sql database and curate the perfect playlist for a wedding given a genre.
    Once you have your playlist, calculate the total duration and cost of the playlist, each song has an associated price.
    If you run into errors when querying the database, try to fix them by making changes to the query.
    Do not come back empty handed, keep trying to query the db until you find a list of songs.

    This is a SQLite database. Before writing any data queries, first discover the schema.
    """ 
    
    def __init__(self, agent: str):
        self.agt = create_agent(model=agent, 
                                system_prompt=self.system_prompt,
                                tools=[query_playlist_db])



@tool
async def travel_agent_tool_call(runtime: ToolRuntime):
    """Travel agent searches for flights to the desired destination wedding location."""
    origin = runtime.state["origin"]
    destination = runtime.state["destination"]
    travel_agent = await TravelAgent.create("gpt-5.4-nano")
    response = await travel_agent.ask(f"Find flights from {origin} to {destination}")
    return response['messages'][-1].content

@tool
async def venue_agent_tool_call(runtime: ToolRuntime):
    """Venue agent chooses the best venue for the given location and capacity."""
    destination = runtime.state["destination"]
    capacity = runtime.state["guest_count"]
    query = f"Find wedding venues in {destination} for {capacity} guests"
    venue_agent = VenueAgent("gpt-5.4-nano")
    response = await venue_agent.ask(query)
    return response['messages'][-1].content

@tool
async def playlist_agent_tool_call(runtime: ToolRuntime):
    """Playlist agent curates the perfect playlist for the given genre."""
    genre = runtime.state["genre"]
    query = f"Find {genre} tracks for wedding playlist"

    playlist_agent = PlaylistAgent("gpt-5.4-nano")
    response = await playlist_agent.ask(query)
    return response['messages'][-1].content

@tool
def update_state(origin: str, destination: str, guest_count: str, genre: str, runtime: ToolRuntime) -> str:
    """Update the state when you know all of the values: origin, destination, guest_count, genre. 
    This tool must be called alone, without any other tool calls. It must complete and return to make,
    the information available to other tools."""
    return Command(update={
        "origin": origin, 
        "destination": destination, 
        "guest_count": guest_count, 
        "genre": genre, 
        "messages": [ToolMessage("Successfully updated state", tool_call_id=runtime.tool_call_id)]}
        )

class WeddingPlanner(Agent):

    system_prompt = """ 
        You are a wedding coordinator. 
        First find all the information you need to update the state. When you have the information, update the state.
        Once that has completed and returned, you can delegate the tasks 
        to your specialists for flights, venues, and playlists.
        Once you have received their answers, coordinate the perfect wedding for me.
    """

    def __init__(self, agent: str):
        self.agt = create_agent(model=agent, 
                                system_prompt=self.system_prompt,
                                state_schema=WeddingState,
                                tools=[travel_agent_tool_call, venue_agent_tool_call, playlist_agent_tool_call, update_state],
                             )

agent = WeddingPlanner(agent="gpt-5.4-nano").agt

        