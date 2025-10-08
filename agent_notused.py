# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import datetime
import os
from zoneinfo import ZoneInfo
import google.auth
from google.adk.agents import LlmAgent
from google.adk.tools import VertexAiSearchTool
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from google.api_core import exceptions as google_exceptions
import logging
import sys
import asyncio

# --- Setup basic logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    stream=sys.stdout,
)

# --- Configuration ---
try:
    _, project_id = google.auth.default()
    os.environ.setdefault("GOOGLE_CLOUD_PROJECT", project_id)
except google.auth.exceptions.DefaultCredentialsError:
    logging.error("Google Cloud authentication failed. Please run 'gcloud auth application-default login'.")
    sys.exit(1)

PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT")
LOCATION = "us-central1"
DATASTORE_ID = "finoptiagent-gcs-store-chunking_1759173969507"

DATASTORE_PATH = (
    f"projects/{PROJECT_ID}/locations/{LOCATION}/collections/default_collection/"
    f"dataStores/{DATASTORE_ID}"
)
logging.info(f"Using DATASTORE_PATH: {DATASTORE_PATH}")

# Constants
APP_NAME = "merged_agent_app"
USER_ID = "user_1"
SESSION_ID = "session_1"
AGENT_NAME = "merged_agent"
GEMINI_MODEL = "gemini-1.5-flash"

# --- Tools ---

def get_weather(query: str) -> str:
    """Simulates a web search. Use it get information on weather.

    Args:
        query: A string containing the location to get weather information for.

    Returns:
        A string with the simulated weather information for the queried location.
    """
    if "sf" in query.lower() or "san francisco" in query.lower():
        return "It's 60 degrees and foggy."
    return "It's 90 degrees and sunny."


def get_current_time(query: str) -> str:
    """Simulates getting the current time for a city.

    Args:
        city: The name of the city to get the current time for.

    Returns:
        A string with the current time information.
    """
    if "sf" in query.lower() or "san francisco" in query.lower():
        tz_identifier = "America/Los_Angeles"
    else:
        return f"Sorry, I don't have timezone information for query: {query}."

    tz = ZoneInfo(tz_identifier)
    now = datetime.datetime.now(tz)
    return f"The current time for query {query} is {now.strftime('%Y-%m-%d %H:%M:%S %Z%z')}"

vertex_search_tool = VertexAiSearchTool(data_store_path=DATASTORE_PATH)

# --- Agent Definition ---
model_config = {"project": PROJECT_ID, "location": LOCATION}

root_agent = LlmAgent(
    name=AGENT_NAME,
    model=GEMINI_MODEL,
    model_config=model_config,
    tools=[get_weather, get_current_time, vertex_search_tool],
    instruction="""You are a helpful AI assistant. You can get the weather, the current time, and answer questions based on a set of documents.
    Use the 'VertexAiSearchTool' to answer questions from the document store.
    """,
    description="A helpful assistant with weather, time, and document search capabilities.",
)

# --- Agent Runner ---
session_service = InMemorySessionService()
runner = Runner(
    agent=root_agent, app_name=APP_NAME, session_service=session_service
)

# --- Interactive Mode ---
async def main_interactive():
    await session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID
    )
    logging.info(f"Starting interactive session for agent '{AGENT_NAME}'. Type 'exit' or 'quit' to end.")
    while True:
        try:
            query = input("You: ")
            if query.lower() in ["exit", "quit"]:
                break
            
            content = types.Content(role='user', parts=[types.Part(text=query)])
            
            async for event in runner.run_async(
                user_id=USER_ID, session_id=SESSION_ID, new_message=content
            ):
                if event.is_final_response() and event.content and event.content.parts:
                    final_response_text = event.content.parts[0].text.strip()
                    print(f"Agent: {final_response_text}")

        except KeyboardInterrupt:
            print("\nExiting interactive mode.")
            break
        except Exception as e:
            logging.error(f"An unexpected error occurred: {e}", exc_info=True)

if __name__ == "__main__":
    try:
        asyncio.run(main_interactive())
    except RuntimeError as e:
        if "cannot be called from a running event loop" in str(e):
            logging.warning("Skipping execution in running event loop (like Colab/Jupyter).")
        else:
            raise e
