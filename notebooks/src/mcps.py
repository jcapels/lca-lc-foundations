from langchain_mcp_adapters.client import MultiServerMCPClient

kiwi = MultiServerMCPClient(
    {
        "travel_server": {
                "transport": "streamable_http",
                "url": "https://mcp.kiwi.com"
            }
    }
)

ticketmaster = MultiServerMCPClient(
    {
  "mcpServers": {
    "mcp-server-ticketmaster": {
      "command": "npx",
      "args": [
        "-y",
        "install",
        "@delorenj/mcp-server-ticketmaster"
      ]
    }
  }
}
)