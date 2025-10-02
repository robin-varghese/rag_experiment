import logging
import sys
from google.cloud import discoveryengine_v1alpha as discoveryengine
from google.api_core import client_options
from google.api_core import exceptions as google_exceptions

# --- Setup basic logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    stream=sys.stdout,
)


def search_vertex_ai_app(
    project_id: str,
    location: str,
    engine_id: str,
    search_query: str,
):
    """
    Invokes the Vertex AI Search app with robust logging and exception handling.

    Args:
        project_id: Your Google Cloud project ID.
        location: The location of the Search app (e.g., "us" or "global").
        engine_id: The ID of your Search app's engine.
        search_query: The query text to search for.

    Returns:
        The search response object on success, None on failure.
    """
    logging.info("--- Starting Vertex AI Search request ---")
    try:
        # Construct the regional API endpoint
        if location == "global":
            api_endpoint = "discoveryengine.googleapis.com"
        else:
            api_endpoint = f"{location}-discoveryengine.googleapis.com"
        
        client_options_config = client_options.ClientOptions(api_endpoint=api_endpoint)
        
        # Create a client with the correct endpoint
        client = discoveryengine.SearchServiceClient(client_options=client_options_config)
        logging.info(f"SearchServiceClient created successfully for endpoint: {api_endpoint}")

        # Manually construct the serving config resource name
        serving_config = (
            f"projects/{project_id}/locations/{location}/collections/default_collection/"
            f"engines/{engine_id}/servingConfigs/default_search"
        )
        logging.info(f"Constructed serving_config path: {serving_config}")

        # Configure the request
        request = discoveryengine.SearchRequest(
            serving_config=serving_config,
            query=search_query,
            page_size=10,
            content_search_spec=discoveryengine.SearchRequest.ContentSearchSpec(
                summary_spec=discoveryengine.SearchRequest.ContentSearchSpec.SummarySpec(
                    summary_result_count=5,
                    include_citations=True,
                ),
                snippet_spec=discoveryengine.SearchRequest.ContentSearchSpec.SnippetSpec(
                    return_snippet=True
                )
            )
        )
        logging.info(f"Executing search for query: '{search_query}'")

        # Make the search API call
        response = client.search(request)
        logging.info("Search request completed successfully.")

        # --- Process and print the response ---
        print("\n" + "=" * 80)
        if response.summary and response.summary.summary_text:
            print(f"GENERATIVE SUMMARY:\n{response.summary.summary_text}")
            
            # --- FIX: USE THE CORRECT PATH TO CITATIONS and move log into safe block ---
            citations = response.summary.summary_with_metadata.citation_metadata.citations
            logging.info(f"Summary generated with {len(citations)} citations.")

        else:
            print("No summary was generated for this query.")
            logging.warning("Response contained no summary.")
        print("=" * 80)

        # Print the search results
        print("\nSEARCH RESULTS:")
        logging.info(f"Found {len(response.results)} search results.")
        if not response.results:
            print("  No results found.")
            
        for i, result in enumerate(response.results):
            doc_data = result.document.derived_struct_data
            title = doc_data.get('title', 'N/A')
            link = doc_data.get('link', 'N/A')
            snippet = "N/A"
            if 'snippets' in doc_data and doc_data['snippets']:
                 snippet = doc_data['snippets'][0].get('snippet', 'N/A').strip()

            print(f"  [{i+1}] Title: {title}")
            print(f"      Link: {link}")
            print(f"      Snippet: {snippet}")
            print("-" * 40)
        
        return response

    except google_exceptions.PermissionDenied as e:
        logging.error(f"Permission Denied: Failed to authenticate.", exc_info=False)
        print("\nERROR: Permission Denied. Ensure you have the correct permissions and have authenticated "
              "correctly (e.g., by running 'gcloud auth application-default login').")
        return None
    except google_exceptions.InvalidArgument as e:
        logging.error(f"Invalid Argument: The request was malformed.", exc_info=False)
        print(f"\nERROR: Invalid Argument. Details: {e}")
        return None
    except Exception as e:
        logging.error(f"An unexpected error occurred during the search request.", exc_info=True)
        print(f"\nAn unexpected error occurred: {e}")
        return None
    finally:
        logging.info("--- Vertex AI Search request finished ---")


if __name__ == "__main__":
    # --- YOUR CONFIGURATION (from screenshots) ---
    PROJECT_ID = "912533822336"
    LOCATION = "us"
    ENGINE_ID = "searche-chunked-data-gcs_1759217500339"

    logging.info("Starting interactive RAG Agent.")

    while True:
        try:
            query = input("Please enter your question (or type 'exit' or 'quit' to stop): ")
            if query.lower() in ["exit", "quit"]:
                break
            if not query:
                print("Please enter a question.")
                continue

            # --- RUN THE SEARCH ---
            search_response = search_vertex_ai_app(
                project_id=PROJECT_ID,
                location=LOCATION,
                engine_id=ENGINE_ID,
                search_query=query,
            )

            if search_response:
                print("\nScript finished successfully.")
            else:
                print("\nScript finished with errors. Please check the log messages above for details.")
        except KeyboardInterrupt:
            print("\nExiting application.")
            break
        except Exception as e:
            logging.error(f"An unexpected error occurred in the main loop: {e}", exc_info=True)
            print("An unexpected error occurred. Please check the logs and restart the application.")

    logging.info("RAG Agent application stopped.")