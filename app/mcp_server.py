"""MCP server: it exposes the moderation model as tools that an LLM agent can call.

Unlike a REST endpoint, a tool is "read" by a language model, not by a programmer:
its name, its docstring, and the descriptions of its parameters are all the model
knows when deciding whether and how to call it. Write them as you would a prompt.
"""

from contextlib import asynccontextmanager
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field, StringConstraints

from app import core


@asynccontextmanager
async def lifespan(server: MCPServer):
    """Load the champion model from the MLflow Registry at startup and discard it at shutdown."""

    core.load_model()

    yield

    core.unload_model()


# Define the server
mcp = MCPServer(
    name="no-toxic-moderation",
    instructions=(
        "Pre-moderates user comments for toxicity. For each comment it returns a "
        "publish/hold_for_review decision, the flagged toxicity categories, and the "
        "per-category probabilities. Use it to screen user-generated content before "
        "it reaches a human moderator."
    ),
    lifespan=lifespan,
)


@mcp.tool()
def get_model_info() -> dict:
    """List the info about the moderation model available to classify comments.

    Returns the model name, its Registry URI, the moderation labels, and the
    per-label decision thresholds (calibrated so that each category catches at
    least 90% of truly toxic comments). Useful to know which categories exist
    before calling `moderate_comment`.
    """

    return core.get_model_info()


@mcp.tool()
def moderate_comment(
    text: Annotated[
        str,
        Field(
            description=(
                "The comment to moderate, written in natural language. "
                "URLs, IP addresses and HTML tags are stripped before classification."
            ),
        ),
        StringConstraints(strip_whitespace=True, min_length=1)
    ],
) -> dict:
    """Classify a single comment and decide whether it can be published or must be held.

    Returns the decision (`publish` if the comment is safe, `hold_for_review` if
    at least one toxicity category exceeded its threshold), the list of flagged
    labels, and the per-category probability scores.
    """

    try:
        result = core.moderate(text)
    except core.ArtifactsNotLoadedError as error:
        # A `ToolError` is reported to the LLM as a failed tool call, with this message
        raise ToolError(str(error)) from error

    return result


if __name__ == "__main__":
    mcp.run()