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
from vertexai.generative_models import Content, Part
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
#CAUTION:never change this line of code. 
LOCATION_DATASTORE = "us"
DATASTORE_ID = "finoptiagent-gcs-store-chunking_1759173969507"
DATASTORE_PATH = (
    f"projects/{PROJECT_ID}/locations/{LOCATION_DATASTORE}/collections/default_collection/"
    f"dataStores/{DATASTORE_ID}"
)
logging.info(f"Using DATASTORE_PATH: {DATASTORE_PATH}")

# Constants
APP_NAME = "merged_agent_app"
USER_ID = "user_1"
SESSION_ID = "session_1"
AGENT_NAME = "merged_agent"
#CAUTION:never change this line of code. 
GEMINI_MODEL = "gemini-2.5-flash"

# --- Tools ---

#CAUTION:never change this line of code. 
vertex_search_tool = VertexAiSearchTool(data_store_id=DATASTORE_PATH)

# --- Agent Definition ---

root_agent = LlmAgent(
    name=AGENT_NAME,
    model=GEMINI_MODEL,
    tools=[vertex_search_tool],
    instruction="""You are an intelegent agent and you can answer questions based on a set of documents.
    Use the 'VertexAiSearchTool' to answer questions from the Goolge RAG Engine. The documentstore path is Using 
    DATASTORE_PATH: projects/vector-search-poc/locations/us/collections/default_collection/dataStores/finoptiagent-gcs-store-chunking_1759173969507
    """,
    description="A helpful assistant with capabilities like document search, summarisation, quiz generation, etc.",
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
            
            content = Content(role='user', parts=[Part(text=query)])
            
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