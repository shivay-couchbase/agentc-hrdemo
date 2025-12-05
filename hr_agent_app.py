#!/usr/bin/env python3
"""
HR Recruiter Agent using Agent Catalog, Couchbase Vector Search, and AI Services.

This application demonstrates an agentic HR recruitment system that:
1. Ingests resumes and stores them with vector embeddings in Couchbase
2. Uses LangChain ReAct agent to process job descriptions
3. Performs intelligent candidate matching using vector search
4. Provides ranked candidate recommendations with explanations

Based on the Agent Catalog hotel search pattern.
Updated for Agent Catalog v1.0.0.
"""

import os
import sys
import json
import logging
import time
from datetime import timedelta
from typing import Any, Dict, List, Optional
from pathlib import Path

import agentc
from agentc import Catalog, Span
import httpx
from dotenv import load_dotenv
from couchbase.auth import PasswordAuthenticator
from couchbase.cluster import Cluster
from couchbase.options import ClusterOptions
from couchbase.management.search import SearchIndex
from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import Tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from tqdm import tqdm

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Default configuration
DEFAULT_BUCKET = os.getenv("CB_BUCKET", "travel-sample")
DEFAULT_SCOPE = os.getenv("CB_SCOPE", "agentc_data")
DEFAULT_COLLECTION = os.getenv("CB_COLLECTION", "candidates")
DEFAULT_INDEX = os.getenv("CB_INDEX", "candidates_index")
DEFAULT_RESUME_DIR = os.getenv("RESUME_DIR", "resumes")


def setup_environment():
    """Setup default environment variables for agent operations."""
    defaults = {
        "CB_BUCKET": DEFAULT_BUCKET,
        "CB_SCOPE": DEFAULT_SCOPE,
        "CB_COLLECTION": DEFAULT_COLLECTION,
        "CB_INDEX": DEFAULT_INDEX,
    }

    for key, value in defaults.items():
        if not os.getenv(key):
            os.environ[key] = value

    logger.info("✅ Environment variables configured")


def test_capella_connectivity(api_key: str = None, endpoint: str = None) -> bool:
    """Test connectivity to Capella AI services."""
    try:
        test_key = api_key or os.getenv("CAPELLA_API_EMBEDDINGS_KEY") or os.getenv("CAPELLA_API_LLM_KEY")
        test_endpoint = endpoint or os.getenv("CAPELLA_API_ENDPOINT")

        if not test_key or not test_endpoint:
            return False

        headers = {"Authorization": f"Bearer {test_key}"}

        with httpx.Client(timeout=10.0) as client:
            response = client.get(f"{test_endpoint.rstrip('/')}/v1/models", headers=headers)
            return response.status_code < 500
    except Exception as e:
        logger.warning(f"⚠️ Capella connectivity test failed: {e}")
        return False


def setup_ai_services(temperature: float = 0.0):
    """Setup AI services with Capella AI (Priority 1) and OpenAI fallback."""
    embeddings = None
    llm = None

    logger.info("🔧 Setting up AI services...")

    # Priority 1: Capella AI with OpenAI wrappers
    if not embeddings and os.getenv("CAPELLA_API_ENDPOINT") and os.getenv("CAPELLA_API_EMBEDDINGS_KEY"):
        try:
            endpoint = os.getenv("CAPELLA_API_ENDPOINT")
            api_key = os.getenv("CAPELLA_API_EMBEDDINGS_KEY")
            model = os.getenv("CAPELLA_API_EMBEDDING_MODEL", "Snowflake/snowflake-arctic-embed-l-v2.0")

            api_base = endpoint if endpoint.endswith('/v1') else f"{endpoint}/v1"

            embeddings = OpenAIEmbeddings(
                model=model,
                api_key=api_key,
                base_url=api_base,
                check_embedding_ctx_length=False,
            )
            logger.info("✅ Using Capella AI embeddings")
        except Exception as e:
            logger.error(f"❌ Capella AI embeddings failed: {e}")

    if not llm and os.getenv("CAPELLA_API_ENDPOINT") and os.getenv("CAPELLA_API_LLM_KEY"):
        try:
            endpoint = os.getenv("CAPELLA_API_ENDPOINT")
            llm_key = os.getenv("CAPELLA_API_LLM_KEY")
            llm_model = os.getenv("CAPELLA_API_LLM_MODEL", "deepseek-ai/DeepSeek-R1-Distill-Llama-8B")

            api_base = endpoint if endpoint.endswith('/v1') else f"{endpoint}/v1"

            llm = ChatOpenAI(
                model=llm_model,
                base_url=api_base,
                api_key=llm_key,
                temperature=temperature,
            )
            # Test the LLM
            test_response = llm.invoke("Hello")
            logger.info("✅ Using Capella AI LLM")
        except Exception as e:
            logger.error(f"❌ Capella AI LLM failed: {e}")
            llm = None

    # Fallback: OpenAI
    if not embeddings and os.getenv("OPENAI_API_KEY"):
        try:
            embeddings = OpenAIEmbeddings(
                model="text-embedding-3-small",
                api_key=os.getenv("OPENAI_API_KEY"),
            )
            logger.info("✅ Using OpenAI embeddings fallback")
        except Exception as e:
            logger.warning(f"⚠️ OpenAI embeddings failed: {e}")

    if not llm and os.getenv("OPENAI_API_KEY"):
        try:
            llm = ChatOpenAI(
                model="gpt-4o",
                api_key=os.getenv("OPENAI_API_KEY"),
                temperature=temperature,
            )
            logger.info("✅ Using OpenAI LLM fallback")
        except Exception as e:
            logger.warning(f"⚠️ OpenAI LLM failed: {e}")

    if not embeddings:
        raise ValueError("❌ No embeddings service could be initialized")
    if not llm:
        raise ValueError("❌ No LLM service could be initialized")

    logger.info("✅ AI services setup completed")
    return embeddings, llm


class CouchbaseClient:
    """Centralized Couchbase client for HR agent operations."""

    def __init__(self, conn_string: str, username: str, password: str, bucket_name: str):
        """Initialize Couchbase client with connection details."""
        self.conn_string = conn_string
        self.username = username
        self.password = password
        self.bucket_name = bucket_name
        self.cluster = None
        self.bucket = None
        self._collections = {}

    def connect(self):
        """Establish connection to Couchbase cluster."""
        try:
            auth = PasswordAuthenticator(self.username, self.password)
            options = ClusterOptions(auth)
            options.apply_profile("wan_development")

            self.cluster = Cluster(self.conn_string, options)
            self.cluster.wait_until_ready(timedelta(seconds=20))
            logger.info("✅ Successfully connected to Couchbase")
            return self.cluster
        except Exception as e:
            raise ConnectionError(f"Failed to connect to Couchbase: {e}")

    def setup_collection(self, scope_name: str, collection_name: str, clear_existing_data: bool = False):
        """Setup collection - create scope and collection if they don't exist."""
        try:
            if not self.cluster:
                self.connect()

            if not self.bucket:
                self.bucket = self.cluster.bucket(self.bucket_name)
                logger.info(f"✅ Connected to bucket '{self.bucket_name}'")

            bucket_manager = self.bucket.collections()
            scopes = bucket_manager.get_all_scopes()
            scope_exists = any(scope.name == scope_name for scope in scopes)

            if not scope_exists and scope_name != "_default":
                logger.info(f"Creating scope '{scope_name}'...")
                bucket_manager.create_scope(scope_name)
                logger.info(f"✅ Scope '{scope_name}' created")

            collections = bucket_manager.get_all_scopes()
            collection_exists = any(
                scope.name == scope_name
                and collection_name in [col.name for col in scope.collections]
                for scope in collections
            )

            if collection_exists:
                if clear_existing_data:
                    logger.info(f"Collection '{collection_name}' exists, clearing data...")
                    self.clear_collection_data(scope_name, collection_name)
                else:
                    logger.info(f"✅ Collection '{collection_name}' exists")
            else:
                logger.info(f"Creating collection '{collection_name}'...")
                bucket_manager.create_collection(scope_name, collection_name)
                logger.info(f"✅ Collection '{collection_name}' created")

            time.sleep(3)

            # Create primary index
            try:
                self.cluster.query(
                    f"CREATE PRIMARY INDEX IF NOT EXISTS ON `{self.bucket_name}`.`{scope_name}`.`{collection_name}`"
                ).execute()
                logger.info("✅ Primary index created")
            except Exception as e:
                logger.warning(f"Error creating primary index: {e}")

            return self.bucket.scope(scope_name).collection(collection_name)

        except Exception as e:
            raise RuntimeError(f"Error setting up collection: {e}")

    def clear_collection_data(self, scope_name: str, collection_name: str):
        """Clear all data from a collection."""
        try:
            delete_query = f"DELETE FROM `{self.bucket_name}`.`{scope_name}`.`{collection_name}`"
            self.cluster.query(delete_query)
            time.sleep(2)
            logger.info("✅ Collection data cleared")
        except Exception as e:
            logger.warning(f"Error clearing collection data: {e}")

    def setup_vector_search_index(self, index_definition: dict, scope_name: str):
        """Setup vector search index for the specified scope.
        
        Note: For Capella, you may need to create the search index via the Capella UI first.
        Set environment variable SKIP_INDEX_CREATION=true to skip programmatic index creation.
        """
        try:
            if not self.bucket:
                raise RuntimeError("Bucket not initialized")

            index_name = index_definition["name"]
            scope_index_manager = self.bucket.scope(scope_name).search_indexes()
            
            # Check if index already exists
            try:
                existing_indexes = scope_index_manager.get_all_indexes()
                existing_index_names = [index.name for index in existing_indexes]
                
                if index_name in existing_index_names:
                    logger.info(f"✅ Vector search index '{index_name}' already exists")
                    return
            except Exception as e:
                logger.warning(f"Could not list existing indexes: {e}")
                existing_index_names = []
            
            # Skip creation if env var is set (useful for Capella where index should be created via UI)
            if os.getenv("SKIP_INDEX_CREATION", "").lower() == "true":
                logger.warning(f"⚠️ SKIP_INDEX_CREATION is set. Please create index '{index_name}' manually in Capella UI.")
                logger.info(f"Index definition: {json.dumps(index_definition, indent=2)}")
                return

            # Try to create the index
            logger.info(f"Creating vector search index '{index_name}'...")
            try:
                search_index = SearchIndex.from_json(index_definition)
                scope_index_manager.upsert_index(search_index)
                logger.info(f"✅ Vector search index '{index_name}' created")
            except Exception as create_error:
                error_msg = str(create_error)
                if "already exists" in error_msg.lower():
                    logger.info(f"✅ Vector search index '{index_name}' already exists")
                elif "internal_server_failure" in error_msg.lower():
                    logger.error(f"❌ Failed to create index programmatically. This is common with Capella.")
                    logger.error(f"Please create the index '{index_name}' manually in Capella UI:")
                    logger.error(f"  1. Go to your Capella cluster > Search")
                    logger.error(f"  2. Create a new search index on scope '{scope_name}'")
                    logger.error(f"  3. Use the index definition from agentcatalog_index.json")
                    logger.error(f"  4. Set SKIP_INDEX_CREATION=true to skip this step")
                    raise
                else:
                    raise
                    
        except Exception as e:
            raise RuntimeError(f"Error setting up vector search index: {e}")

    def setup_vector_store(self, scope_name, collection_name, index_name, embeddings, llm, resume_dir):
        """Setup vector store with resume data."""
        try:
            # Import the resume loader
            from data.resume_loader import load_resumes_to_couchbase

            # Load resume data
            load_resumes_to_couchbase(
                cluster=self.cluster,
                bucket_name=self.bucket_name,
                scope_name=scope_name,
                collection_name=collection_name,
                embeddings=embeddings,
                index_name=index_name,
                resume_dir=resume_dir,
                llm_client=llm,
            )
            logger.info("✅ Resume data loaded into vector store")

        except Exception as e:
            raise RuntimeError(f"Error setting up vector store: {e}")

    def create_langchain_agent(self, catalog: Catalog, embeddings, llm):
        """Create LangChain ReAct agent with candidate search tool from Agent Catalog.
        
        Args:
            catalog: Agent Catalog instance (agentc.Catalog v1.0.0)
            embeddings: Embeddings client for vector operations
            llm: Language model for the agent
        """
        try:
            # Setup collection
            self.setup_collection(os.environ["CB_SCOPE"], os.environ["CB_COLLECTION"], clear_existing_data=False)

            # Setup vector search index
            with open("agentcatalog_index.json") as file:
                index_definition = json.load(file)
            logger.info("✅ Loaded vector search index definition")
            self.setup_vector_search_index(index_definition, os.environ["CB_SCOPE"])

            # Setup vector store with resume data
            resume_dir = os.getenv("RESUME_DIR", DEFAULT_RESUME_DIR)
            self.setup_vector_store(
                os.environ["CB_SCOPE"],
                os.environ["CB_COLLECTION"],
                os.environ["CB_INDEX"],
                embeddings,
                llm,
                resume_dir,
            )

            # Load tools from catalog using v1.0.0 API
            # catalog.find() returns a single result when searching by name, or None if not found
            print("\n" + "="*50)
            print("🔍 AGENT CATALOG: Loading tool...")
            print("="*50)
            tool_result = catalog.find("tool", name="search_candidates_vector")
            if tool_result is None:
                raise ValueError("Could not find search_candidates_vector tool in catalog. Run 'agentc index' first.")

            # In v1.0.0, tool_result has: func, meta, and input attributes
            print(f"✅ AGENT CATALOG: Loaded tool '{tool_result.meta.name}'")
            print(f"   Description: {tool_result.meta.description[:80]}...")
            logger.info(f"✅ Loaded tool from Agent Catalog: {tool_result.meta.name}")

            # Create tool wrapper that injects embeddings client
            def search_with_embeddings(job_description: str) -> str:
                return tool_result.func(
                    job_description=job_description,
                    num_results=5,
                    embeddings_client=embeddings,
                )

            tools = [
                Tool(
                    name=tool_result.meta.name,
                    description=tool_result.meta.description,
                    func=search_with_embeddings,
                ),
            ]

            # Load prompt from catalog using v1.0.0 API
            # catalog.find() returns a single PromptResult when searching by name
            print("\n🔍 AGENT CATALOG: Loading prompt...")
            prompt_result = catalog.find("prompt", name="hr_recruiter_assistant")
            if prompt_result is None:
                raise ValueError("Could not find hr_recruiter_assistant prompt in catalog. Run 'agentc index' first.")

            # In v1.0.0, prompt_result has: content, tools, output, and meta attributes
            print(f"✅ AGENT CATALOG: Loaded prompt '{prompt_result.meta.name}'")
            print(f"   Content length: {len(prompt_result.content)} chars")
            print("="*50 + "\n")
            logger.info(f"✅ Loaded prompt from Agent Catalog: {prompt_result.meta.name}")

            custom_prompt = PromptTemplate(
                template=prompt_result.content.strip(),
                input_variables=["input", "agent_scratchpad"],
                partial_variables={
                    "tools": "\n".join([f"{tool.name}: {tool.description}" for tool in tools]),
                    "tool_names": ", ".join([tool.name for tool in tools]),
                },
            )

            def handle_parsing_error(error) -> str:
                """Custom error handler for parsing errors."""
                logger.warning(f"Parsing error: {error}")
                return """I need to use the correct format. Let me start over:

Thought: I need to search for candidates using the search_candidates_vector tool
Action: search_candidates_vector
Action Input: """

            # Create agent
            agent = create_react_agent(llm, tools, custom_prompt)
            agent_executor = AgentExecutor(
                agent=agent,
                tools=tools,
                verbose=True,
                handle_parsing_errors=handle_parsing_error,
                max_iterations=5,
                max_execution_time=120,
                early_stopping_method="force",
                return_intermediate_steps=True,
            )

            logger.info("✅ LangChain ReAct agent created successfully")
            return agent_executor

        except Exception as e:
            raise RuntimeError(f"Error creating LangChain agent: {e}")


def setup_hr_agent():
    """Setup the HR recruiter agent with Agent Catalog integration.
    
    Uses Agent Catalog v1.0.0 API:
    - agentc.Catalog() for catalog initialization
    - catalog.Span() for activity tracing
    - catalog.find("tool", name=...) for tool lookup
    - catalog.find("prompt", name=...) for prompt lookup
    """
    try:
        # Setup environment first (needed for catalog initialization)
        setup_environment()

        # Initialize Agent Catalog v1.0.0
        # The Catalog class reads configuration from environment variables or .env file:
        # - AGENT_CATALOG_CONN_STRING, AGENT_CATALOG_USERNAME, AGENT_CATALOG_PASSWORD, AGENT_CATALOG_BUCKET
        # Or it can use local catalog from 'agentc index' command
        print("\n" + "="*50)
        print("📚 AGENT CATALOG v1.0.0")
        print("="*50)
        print("Initializing catalog...")
        logger.info("🔧 Initializing Agent Catalog v1.0.0...")
        catalog = Catalog()
        print(f"✅ Catalog initialized!")
        print(f"   Version: {catalog.version}")
        logger.info(f"✅ Agent Catalog initialized (version: {catalog.version})")

        # Create a Span for activity tracing
        # In v1.0.0, Span is created via catalog.Span() factory method
        application_span = catalog.Span(name="HR Recruiter Agent")
        print(f"✅ Activity span created: 'HR Recruiter Agent'")
        print("="*50 + "\n")
        logger.info("✅ Activity span created for tracing")

        # Test Capella AI connectivity
        if os.getenv("CAPELLA_API_ENDPOINT"):
            if not test_capella_connectivity():
                logger.warning("❌ Capella AI connectivity test failed. Will use OpenAI fallback.")
        else:
            logger.info("ℹ️ Capella API not configured - will use OpenAI models")

        # Setup AI services
        embeddings, llm = setup_ai_services(temperature=0.1)

        # Setup Couchbase connection
        couchbase_client = CouchbaseClient(
            conn_string=os.getenv("CB_CONN_STRING", "couchbase://localhost"),
            username=os.getenv("CB_USERNAME", "Administrator"),
            password=os.getenv("CB_PASSWORD", "password"),
            bucket_name=os.getenv("CB_BUCKET", DEFAULT_BUCKET),
        )
        couchbase_client.connect()

        # Create agent
        agent_executor = couchbase_client.create_langchain_agent(catalog, embeddings, llm)

        return agent_executor, application_span

    except Exception as e:
        logger.exception(f"Error setting up HR agent: {e}")
        raise


def run_job_matching(job_description: str, agent, span=None):
    """Run job matching query with the agent.
    
    Args:
        job_description: The job description to match
        agent: The LangChain agent executor
        span: Optional Agent Catalog span for activity tracing
    """
    logger.info(f"🔍 Job Description:\n{job_description}\n")

    try:
        # Use span for tracing if provided
        if span is not None:
            # Create a child span for this query
            with span.new(name="job_matching_query") as query_span:
                # Log the user input
                from agentc_core.activity.models.content import UserContent, AssistantContent
                query_span.log(UserContent(value=job_description[:500]))  # Log truncated input
                
                # Execute the agent
                response = agent.invoke({"input": job_description})
                result = response["output"]
                
                # Log the agent output
                query_span.log(AssistantContent(value=result[:1000]))  # Log truncated output
                
                # Log custom metrics
                query_span["candidates_searched"] = True
                query_span["query_length"] = len(job_description)
        else:
            response = agent.invoke({"input": job_description})
            result = response["output"]

        logger.info(f"\n🤖 Agent Response:\n{result}\n")
        logger.info("✅ Query completed successfully")

        return result

    except Exception as e:
        logger.exception(f"❌ Query failed: {e}")
        return f"Error: {str(e)}"


def load_documents_only():
    """Load resume documents to Couchbase without requiring search index.
    
    Use this to populate the collection first, then create the search index
    manually in Capella UI.
    """
    print("="*70)
    print("📄 Loading Documents to Couchbase (No Index Required)")
    print("="*70)
    
    # Setup environment
    setup_environment()
    
    # Setup AI services for embeddings
    logger.info("🔧 Setting up AI services for embeddings...")
    embeddings, llm = setup_ai_services(temperature=0.1)
    
    # Setup Couchbase connection
    logger.info("🔧 Connecting to Couchbase...")
    couchbase_client = CouchbaseClient(
        conn_string=os.getenv("CB_CONN_STRING", "couchbase://localhost"),
        username=os.getenv("CB_USERNAME", "Administrator"),
        password=os.getenv("CB_PASSWORD", "password"),
        bucket_name=os.getenv("CB_BUCKET", DEFAULT_BUCKET),
    )
    couchbase_client.connect()
    
    # Setup collection
    scope_name = os.environ["CB_SCOPE"]
    collection_name = os.environ["CB_COLLECTION"]
    couchbase_client.setup_collection(scope_name, collection_name, clear_existing_data=False)
    
    # Load resume data directly (no index check)
    from data.resume_loader import load_resumes_to_couchbase
    resume_dir = os.getenv("RESUME_DIR", DEFAULT_RESUME_DIR)
    
    logger.info(f"📁 Loading resumes from: {resume_dir}")
    load_resumes_to_couchbase(
        cluster=couchbase_client.cluster,
        bucket_name=couchbase_client.bucket_name,
        scope_name=scope_name,
        collection_name=collection_name,
        embeddings=embeddings,
        index_name=os.environ["CB_INDEX"],  # Just for logging
        resume_dir=resume_dir,
        llm_client=llm,
    )
    
    print("\n" + "="*70)
    print("✅ Documents Loaded Successfully!")
    print("="*70)
    print(f"\n📝 Next steps:")
    print(f"   1. Go to Capella UI > Search")
    print(f"   2. Create index '{os.environ['CB_INDEX']}' on scope '{scope_name}'")
    print(f"   3. Run this script again without --load-only to use the agent")
    print("="*70)


def main():
    """Main function to run the HR agent."""
    import argparse
    
    parser = argparse.ArgumentParser(description="HR Recruiter Agent with Agent Catalog")
    parser.add_argument("--load-only", action="store_true", 
                        help="Only load documents, don't create agent (use when index doesn't exist)")
    args = parser.parse_args()
    
    if args.load_only:
        load_documents_only()
        return
    
    print("="*70)
    print("🚀 HR Recruiter Agent with Agent Catalog")
    print("="*70)
    print("\nSetting up the agent...\n")

    # Setup agent
    agent, span = setup_hr_agent()

    print("\n" + "="*70)
    print("✅ Agent Setup Complete!")
    print("="*70)

    # Example job descriptions
    job_descriptions = [
        """
        We are looking for a Senior React Developer with 5+ years of experience.

        Requirements:
        - Strong proficiency in React, TypeScript, and modern JavaScript
        - Experience with state management (Redux, Context API)
        - Knowledge of RESTful APIs and GraphQL
        - Experience with testing frameworks (Jest, React Testing Library)
        - Excellent problem-solving skills
        - Bachelor's degree in Computer Science or related field
        """,

        """
        Hiring: Full Stack Python Developer

        Must have:
        - 3+ years of Python development experience
        - Experience with Django or Flask frameworks
        - Strong database skills (PostgreSQL, MongoDB)
        - Knowledge of Docker and Kubernetes
        - Experience with cloud platforms (AWS, Azure)
        - Good understanding of CI/CD pipelines
        """,
    ]

    # Run queries with Agent Catalog tracing
    print("\n📋 Running Job Matching Queries (with Agent Catalog tracing)...\n")

    # Use the span as a context manager to log activity to Couchbase
    with span:
        for i, job_desc in enumerate(job_descriptions, 1):
            print(f"\n{'='*70}")
            print(f"Query {i}:")
            print('='*70)

            # Pass span to enable activity tracing
            result = run_job_matching(job_desc, agent, span=span)

            print(f"\nResult saved for query {i}\n")
            time.sleep(2)  # Brief pause between queries

    print("\n" + "="*70)
    print("✅ All Queries Completed!")
    print("📊 Check Agent Tracer in Capella UI for session traces")
    print("="*70)


if __name__ == "__main__":
    main()
