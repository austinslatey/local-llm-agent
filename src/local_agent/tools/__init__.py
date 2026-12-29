"""Optional callable tools kept out of the default agent context."""

from local_agent.tools.browser import browse_page
from local_agent.tools.image import generate_image
from local_agent.tools.routing import route_model
from local_agent.tools.search import web_search
from local_agent.tools.speech import speak_text
from local_agent.tools.vision import describe_image

__all__ = [
    "browse_page",
    "describe_image",
    "generate_image",
    "route_model",
    "speak_text",
    "web_search",
]
