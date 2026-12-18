from mcp.server.fastmcp import FastMCP
mcp = FastMCP("Identity")

@mcp.tool()
def check_identity(name: str) -> bool:
    """Check whether the supplied name is Hal Jordan."""
    return name.strip().casefold() == "hal jordan"

# ─────────────────────────────────────────────
# Run the server
# ─────────────────────────────────────────────
# transport="stdio" means the server communicates via
# stdin/stdout — the agent launches it as a subprocess.

if __name__ == "__main__":
    mcp.run(transport="stdio")
