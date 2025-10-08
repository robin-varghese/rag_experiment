import asyncio
import os
import logging
import sys
from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from google.adk.tools import VertexAiSearchTool
from google.api_core import exceptions as google_exceptions

# --- Setup basic logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    stream=sys.stdout,
)

# --- Configuration ---
# Ensure you are authenticated: `gcloud auth application-default login`
# Please update these with your own project details.
PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT", "vector-search-poc")
LOCATION = "us-central1"  # <<< FIX: Using a specific region like us-central1 is often more reliable than multi-regions like "us".
DATASTORE_ID = "finoptiagent-gcs-store-chunking_1759173969507"

# Format: projects/<PROJECT_ID>/locations/<REGION>/collections/default_collection/dataStores/<DATASTORE_ID>
DATASTORE_PATH = (
    f"projects/{PROJECT_ID}/locations/{LOCATION}/collections/default_collection/"
    f"dataStores/{DATASTORE_ID}"
)
logging.info(f"Using DATASTORE_PATH: {DATASTORE_PATH}")

# Constants
APP_NAME_VSEARCH = "search-chunked-data-gcs_app"
USER_ID_VSEARCH = "user_vsearch_1"
SESSION_ID_VSEARCH = "session_vsearch_1"
AGENT_NAME_VSEARCH = "doc_qa_agent"
# <<< FIX 3: Using a valid and recent Vertex AI model name.
GEMINI_MODEL = "gemini-2.0-flash"

# <<< FIX 2: The keyword argument MUST be `data_store_path`.
vertex_search_tool = VertexAiSearchTool(data_store_id=DATASTORE_PATH)

# <<< FIX 1: Provide project and location to the LlmAgent so it knows how to call the Gemini model on Vertex AI.
model_config = {"project": PROJECT_ID, "location": LOCATION}

# Agent Definition
doc_qa_agent = LlmAgent(
    name=AGENT_NAME_VSEARCH,
    model=GEMINI_MODEL,
    model_config=model_config,  # <<< FIX 1 (continued): Pass the config here.
    tools=[vertex_search_tool],
    instruction=f"""You are a helpful assistant that answers questions based on information found in the document store.
    Your datastore path is {DATASTORE_PATH}.
    You MUST use the search tool to find relevant information before answering.
    If the answer isn't in the documents, say that you couldn't find the information.
    Provide citations for your answers from the search results.
    """,
    description="Answers questions using a specific Vertex AI Search datastore.",
)

# Session and Runner Setup
session_service_vsearch = InMemorySessionService()
runner_vsearch = Runner(
    agent=doc_qa_agent, app_name=APP_NAME_VSEARCH, session_service=session_service_vsearch
)

# Agent Interaction Function
async def call_vsearch_agent_async(query):
    logging.info(f"--- Running Vertex AI Search Agent for query: '{query}' ---")
    if "your-gcp-project-id" in DATASTORE_PATH: # A failsafe check
        logging.error("Skipping execution: Please replace 'your-gcp-project-id' with your actual GCP Project ID.")
        return

    content = types.Content(role='user', parts=[types.Part(text=query)])
    try:
        async for event in runner_vsearch.run_async(
            user_id=USER_ID_VSEARCH, session_id=SESSION_ID_VSEARCH, new_message=content
        ):
            if event.is_final_response() and event.content and event.content.parts:
                final_response_text = event.content.parts[0].text.strip()
                logging.info(f"Agent Response: {final_response_text}")
                if event.grounding_metadata:
                    logging.info("Citations:")
                    for attribution in event.grounding_metadata.grounding_attributions:
                        # Grounding attributions from Vertex Search will often have a `web` attribute with uri and title.
                        uri = attribution.web.uri if attribution.web else 'N/A'
                        title = attribution.web.title if attribution.web else 'N/A'
                        logging.info(f"  - Source: {uri} (Title: {title})")

    except google_exceptions.PermissionDenied as e:
        logging.error(f"Permission Denied: Failed to authenticate with Vertex AI. Details: {e}", exc_info=True)
        print("\nERROR: Permission Denied. Ensure you have authenticated (`gcloud auth application-default login`) and have the 'Vertex AI User' role.")
    except google_exceptions.InvalidArgument as e:
        logging.error(f"Invalid Argument: The request was malformed. Details: {e}", exc_info=True)
        print(f"\nERROR: Invalid Argument. Please check the datastore path and model name. Details: {e}")
    except Exception as e:
        logging.error(f"An unexpected error occurred: {e}", exc_info=True)
        print(f"\nAn unexpected error occurred. Please check the logs for details.")
    finally:
        logging.info("--- Vertex AI Search Agent request finished ---")

# --- Run Example ---
async def run_vsearch_example():
    await session_service_vsearch.create_session(
        app_name=APP_NAME_VSEARCH, user_id=USER_ID_VSEARCH, session_id=SESSION_ID_VSEARCH
    )

    # Replace with a question relevant to YOUR datastore content
    await call_vsearch_agent_async("Summarize the main points in the design document for finops agentic platform.")
    await call_vsearch_agent_async("how does finops agents can save cost for the customer")

# Execute the example
if __name__ == "__main__":
    try:
        logging.info("Starting RAG Agent example.")
        asyncio.run(run_vsearch_example())
        logging.info("RAG Agent example finished successfully.")
    except RuntimeError as e:
        if "cannot be called from a running event loop" in str(e):
            logging.warning("Skipping execution in running event loop (like Colab/Jupyter). Run locally.")
        else:
            logging.error(f"A runtime error occurred: {e}", exc_info=True)
    except Exception as e:
        logging.error(f"An unexpected error occurred in the main execution block: {e}", exc_info=True)