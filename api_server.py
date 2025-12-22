#!/usr/bin/env python3
"""
FastAPI server for the Agentic HR Recruitment System.

This API wraps the Agent Catalog HR agent and provides REST endpoints
for the React frontend to interact with the intelligent candidate matching system.

Updated for Agent Catalog v1.0.0.
"""

import os
import sys
import json
import logging
import asyncio
from datetime import timedelta
from typing import List, Dict, Any, Optional
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
import uvicorn
from dotenv import load_dotenv

# Import agent components - Updated for v1.0.0
from agentc import Catalog, Span
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# Import our HR agent modules
from hr_agent_app import (
    CouchbaseClient,
    setup_environment,
    setup_ai_services,
    test_capella_connectivity,
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(
    title="Agentic HR Recruitment API",
    description="AI-powered candidate matching using Agent Catalog and Couchbase Vector Search",
    version="1.0.0",
)

# Configure CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",  # Vite default port
        "http://localhost:3000",  # Alternative port
        "http://localhost:8080",
        "*",  # Allow all origins in development
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global agent instance
agent_executor = None
embeddings = None
llm = None
couchbase_client = None
catalog = None


# Pydantic models for API requests/responses
class JobMatchRequest(BaseModel):
    """Request model for job matching."""
    job_description: str = Field(..., description="The job description text to match against")
    num_results: int = Field(5, ge=1, le=20, description="Number of top candidates to return")


class CandidateResponse(BaseModel):
    """Response model for a single candidate."""
    name: str
    email: Optional[str] = None
    location: Optional[str] = None
    years_experience: int = 0
    skills: List[str] = []
    technical_skills: List[str] = []
    summary: Optional[str] = None
    match_score: float = 0.0


class JobMatchResponse(BaseModel):
    """Response model for job matching."""
    candidates: List[CandidateResponse]
    agent_reasoning: str
    total_found: int
    query_time_seconds: float


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    agent_initialized: bool
    couchbase_connected: bool
    ai_services_available: bool


class ResumeUploadResponse(BaseModel):
    """Response for resume upload."""
    success: bool
    message: str
    filename: str
    candidate_name: Optional[str] = None


class ErrorResponse(BaseModel):
    """Error response model."""
    error: str
    detail: Optional[str] = None


# Startup and shutdown events
@app.on_event("startup")
async def startup_event():
    """Initialize the agent on startup.
    
    Uses Agent Catalog v1.0.0 API for catalog initialization.
    """
    global agent_executor, embeddings, llm, couchbase_client, catalog

    try:
        logger.info("🚀 Starting Agentic HR API Server...")

        # Setup environment
        setup_environment()

        # Test Capella AI connectivity
        if os.getenv("CAPELLA_API_ENDPOINT"):
            if not test_capella_connectivity():
                logger.warning("❌ Capella AI test failed, will use OpenAI fallback")

        # Initialize Agent Catalog v1.0.0
        # The Catalog class reads configuration from environment variables or .env file
        logger.info("🔧 Initializing Agent Catalog v1.0.0...")
        catalog = Catalog()
        logger.info(f"✅ Agent Catalog initialized (version: {catalog.version})")

        # Setup AI services
        logger.info("🔧 Setting up AI services...")
        embeddings, llm = setup_ai_services(temperature=0.1)

        # Setup Couchbase connection
        logger.info("🔧 Connecting to Couchbase...")
        couchbase_client = CouchbaseClient(
            conn_string=os.getenv("CB_CONN_STRING", "couchbase://localhost"),
            username=os.getenv("CB_USERNAME", "Administrator"),
            password=os.getenv("CB_PASSWORD", "password"),
            bucket_name=os.getenv("CB_BUCKET", "travel-sample"),
        )
        couchbase_client.connect()

        # Create agent
        logger.info("🤖 Creating LangChain agent...")
        agent_executor = couchbase_client.create_langchain_agent(catalog, embeddings, llm)

        logger.info("✅ Agentic HR API Server started successfully!")

    except Exception as e:
        logger.exception(f"❌ Failed to initialize agent: {e}")
        # Don't prevent startup, but log the error
        agent_executor = None


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    logger.info("👋 Shutting down Agentic HR API Server...")


# API Endpoints

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Agentic HR Recruitment API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    agent_ok = agent_executor is not None
    couchbase_ok = couchbase_client is not None and couchbase_client.cluster is not None
    ai_ok = embeddings is not None and llm is not None

    status = "healthy" if (agent_ok and couchbase_ok and ai_ok) else "degraded"

    return HealthResponse(
        status=status,
        agent_initialized=agent_ok,
        couchbase_connected=couchbase_ok,
        ai_services_available=ai_ok,
    )


@app.post("/api/match", response_model=JobMatchResponse)
async def match_candidates(request: JobMatchRequest):
    """
    Match candidates to a job description using the AI agent.

    This endpoint uses the LangChain ReAct agent to:
    1. Analyze the job description
    2. Search for matching candidates using vector similarity
    3. Provide ranked recommendations with reasoning
    """
    if agent_executor is None:
        raise HTTPException(
            status_code=503,
            detail="Agent not initialized. Please check server logs and restart."
        )

    try:
        import time
        import concurrent.futures
        start_time = time.time()

        logger.info(f"🔍 Processing job match request: {request.job_description[:100]}...")

        # Run the agent with timeout using thread pool
        def run_agent():
            return agent_executor.invoke({"input": request.job_description})
        
        # Execute with 60 second timeout
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(run_agent)
            try:
                response = future.result(timeout=60)
            except concurrent.futures.TimeoutError:
                logger.warning("⏰ Agent execution timed out after 60 seconds")
                response = {"output": "Search timed out. Please try a shorter query.", "intermediate_steps": []}

        # Extract the agent's response
        agent_output = response.get("output", "")
        intermediate_steps = response.get("intermediate_steps", [])

        # Try to extract structured candidate data from the agent's response
        # The agent should have called the search tool which returns candidate data
        candidates = []

        # Look through intermediate steps to find tool results (PRIORITIZE THIS)
        for step in intermediate_steps:
            if len(step) >= 2:
                action, observation = step
                if "search_candidates_vector" in str(action):
                    # Parse the observation text to extract candidate info
                    logger.info(f"📋 Found search results in intermediate steps")
                    candidates_data = parse_candidates_from_text(str(observation))
                    candidates.extend(candidates_data)

        # If no candidates from intermediate steps, try to parse from final output
        if not candidates:
            candidates = parse_candidates_from_text(agent_output)

        query_time = time.time() - start_time

        logger.info(f"✅ Found {len(candidates)} candidates in {query_time:.2f}s")

        return JobMatchResponse(
            candidates=candidates,
            agent_reasoning=agent_output if agent_output else "Results extracted from vector search. See candidates below.",
            total_found=len(candidates),
            query_time_seconds=round(query_time, 2),
        )

    except Exception as e:
        logger.exception(f"❌ Error processing match request: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def parse_candidates_from_text(text: str) -> List[CandidateResponse]:
    """
    Parse candidate information from agent's text output.
    This is a helper function to extract structured data from natural language.
    """
    candidates = []

    # Try to find candidate blocks in the text
    # Look for patterns like "**Candidate 1: Name**" or "1. **Name**"
    import re

    # Pattern to find candidate sections
    candidate_pattern = r'\*\*(?:Candidate \d+:|[^\*]+)\*\*'
    matches = re.finditer(candidate_pattern, text)

    for match in matches:
        start = match.start()
        # Find the next candidate or end of text
        next_match = re.search(candidate_pattern, text[start + len(match.group()):])
        end = start + len(match.group()) + next_match.start() if next_match else len(text)

        candidate_block = text[start:end]

        # Extract candidate data
        candidate_data = extract_candidate_data(candidate_block)
        if candidate_data:
            candidates.append(candidate_data)

    # If no structured candidates found, return a default response
    if not candidates:
        candidates.append(CandidateResponse(
            name="Results in agent reasoning",
            email="",
            location="",
            years_experience=0,
            skills=[],
            technical_skills=[],
            summary="See agent reasoning for full details",
            match_score=0.0,
        ))

    return candidates


def extract_candidate_data(text: str) -> Optional[CandidateResponse]:
    """Extract structured candidate data from a text block."""
    import re

    try:
        # Extract name
        name_match = re.search(r'\*\*(?:Candidate \d+: )?([^\*\n]+)\*\*', text)
        name = name_match.group(1).strip() if name_match else "Unknown"

        # Extract email
        email_match = re.search(r'Email:\s*([^\n]+)', text)
        email = email_match.group(1).strip() if email_match else None

        # Extract location
        location_match = re.search(r'Location:\s*([^\n]+)', text)
        location = location_match.group(1).strip() if location_match else None

        # Extract years of experience
        years_match = re.search(r'(?:Years of Experience|Experience):\s*(\d+)', text)
        years_experience = int(years_match.group(1)) if years_match else 0

        # Extract match score
        score_match = re.search(r'Match Score:\s*([\d.]+)', text)
        match_score = float(score_match.group(1)) if score_match else 0.0

        # Extract skills
        skills_match = re.search(r'Skills:\s*([^\n]+)', text)
        skills = [s.strip() for s in skills_match.group(1).split(',')] if skills_match else []

        # Extract technical skills
        tech_skills_match = re.search(r'Technical Skills:\s*([^\n]+)', text)
        technical_skills = [s.strip() for s in tech_skills_match.group(1).split(',')] if tech_skills_match else []

        # Extract summary
        summary_match = re.search(r'Summary:\s*([^\n]+)', text)
        summary = summary_match.group(1).strip() if summary_match else None

        return CandidateResponse(
            name=name,
            email=email,
            location=location,
            years_experience=years_experience,
            skills=skills,
            technical_skills=technical_skills,
            summary=summary,
            match_score=match_score,
        )
    except Exception as e:
        logger.warning(f"Error extracting candidate data: {e}")
        return None


@app.post("/api/upload-resume", response_model=ResumeUploadResponse)
async def upload_resume(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    """
    Upload a resume PDF for processing.

    The resume will be:
    1. Saved to the resumes directory
    2. Processed in the background (parsing + embedding generation)
    3. Stored in Couchbase for future searches
    """
    if not file.filename.endswith('.pdf'):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported"
        )

    try:
        # Save file to resumes directory
        resume_dir = Path(os.getenv("RESUME_DIR", "resumes"))
        resume_dir.mkdir(exist_ok=True)

        file_path = resume_dir / file.filename

        # Save uploaded file
        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)

        logger.info(f"📄 Saved resume: {file.filename}")

        # Schedule background processing
        background_tasks.add_task(
            process_resume_background,
            file_path,
            file.filename
        )

        return ResumeUploadResponse(
            success=True,
            message="Resume uploaded successfully and queued for processing",
            filename=file.filename,
        )

    except Exception as e:
        logger.exception(f"❌ Error uploading resume: {e}")
        raise HTTPException(status_code=500, detail=str(e))


async def process_resume_background(file_path: Path, filename: str):
    """Background task to process uploaded resume."""
    try:
        logger.info(f"🔄 Processing resume in background: {filename}")

        # Import resume processing functions
        from data.resume_loader import (
            extract_text_from_pdf,
            analyze_resume_with_llm,
            format_candidate_for_embedding,
        )
        from langchain_couchbase.vectorstores import CouchbaseVectorStore

        # Extract text
        text = extract_text_from_pdf(str(file_path))
        if not text.strip():
            logger.warning(f"No text extracted from {filename}")
            return

        # Analyze with LLM
        analysis = analyze_resume_with_llm(text, llm)
        analysis["filename"] = filename

        # Format for embedding
        formatted_text = format_candidate_for_embedding(analysis)

        # Store in Couchbase
        if couchbase_client and embeddings:
            vector_store = CouchbaseVectorStore(
                cluster=couchbase_client.cluster,
                bucket_name=os.getenv("CB_BUCKET", "travel-sample"),
                scope_name=os.getenv("CB_SCOPE", "agentc_data"),
                collection_name=os.getenv("CB_COLLECTION", "candidates"),
                embedding=embeddings,
                index_name=os.getenv("CB_INDEX", "candidates_index"),
            )

            vector_store.add_texts(
                texts=[formatted_text],
                metadatas=[analysis],
            )

            logger.info(f"✅ Successfully processed resume: {filename}")
        else:
            logger.warning("Cannot store resume - Couchbase client not initialized")

    except Exception as e:
        logger.exception(f"❌ Error processing resume {filename}: {e}")


@app.get("/api/candidates", response_model=List[CandidateResponse])
async def list_candidates(limit: int = 10, offset: int = 0):
    """
    List all candidates in the database.

    Useful for browsing the candidate pool or testing.
    """
    if couchbase_client is None or couchbase_client.cluster is None:
        raise HTTPException(
            status_code=503,
            detail="Database not connected"
        )

    try:
        bucket_name = os.getenv("CB_BUCKET", "travel-sample")
        scope_name = os.getenv("CB_SCOPE", "agentc_data")
        collection_name = os.getenv("CB_COLLECTION", "candidates")

        # Query candidates
        query = f"""
            SELECT name, email, location, years_experience, skills, technical_skills, summary
            FROM `{bucket_name}`.`{scope_name}`.`{collection_name}`
            LIMIT {limit} OFFSET {offset}
        """

        result = couchbase_client.cluster.query(query)

        candidates = []
        for row in result:
            candidates.append(CandidateResponse(
                name=row.get("name", "Unknown"),
                email=row.get("email"),
                location=row.get("location"),
                years_experience=row.get("years_experience", 0),
                skills=row.get("skills", []),
                technical_skills=row.get("technical_skills", []),
                summary=row.get("summary"),
                match_score=0.0,
            ))

        return candidates

    except Exception as e:
        logger.exception(f"❌ Error listing candidates: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/stats", response_model=Dict[str, Any])
async def get_stats():
    """
    Get statistics about the candidate database.
    """
    if couchbase_client is None or couchbase_client.cluster is None:
        raise HTTPException(
            status_code=503,
            detail="Database not connected"
        )

    try:
        bucket_name = os.getenv("CB_BUCKET", "travel-sample")
        scope_name = os.getenv("CB_SCOPE", "agentc_data")
        collection_name = os.getenv("CB_COLLECTION", "candidates")

        # Get total count
        count_query = f"SELECT COUNT(*) as count FROM `{bucket_name}`.`{scope_name}`.`{collection_name}`"
        count_result = couchbase_client.cluster.query(count_query)
        total_candidates = list(count_result)[0]["count"]

        # Get skills distribution
        skills_query = f"""
            SELECT DISTINCT skill
            FROM `{bucket_name}`.`{scope_name}`.`{collection_name}` AS c
            UNNEST c.skills AS skill
            LIMIT 50
        """
        skills_result = couchbase_client.cluster.query(skills_query)
        top_skills = [row["skill"] for row in skills_result]

        return {
            "total_candidates": total_candidates,
            "top_skills": top_skills[:20],
            "database_status": "connected",
        }

    except Exception as e:
        logger.exception(f"❌ Error getting stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/search", response_model=JobMatchResponse)
async def search_candidates_direct(request: JobMatchRequest):
    """
    Direct vector search for candidates (FAST - bypasses agent reasoning).
    
    This endpoint directly calls the vector search tool without the ReAct agent loop,
    providing near-instant results.
    """
    if embeddings is None or couchbase_client is None:
        raise HTTPException(
            status_code=503,
            detail="Services not initialized. Please check server logs."
        )

    try:
        import time
        start_time = time.time()

        logger.info(f"⚡ Direct search request: {request.job_description[:100]}...")

        # Import the search tool directly
        from tools.search_candidates_vector import search_candidates_vector
        
        # Call the search tool directly
        results = search_candidates_vector(
            job_description=request.job_description,
            num_results=request.num_results,
            embeddings_client=embeddings,
        )

        # Parse the results
        candidates = parse_candidates_from_text(results)

        query_time = time.time() - start_time

        logger.info(f"⚡ Direct search found {len(candidates)} candidates in {query_time:.2f}s")

        return JobMatchResponse(
            candidates=candidates,
            agent_reasoning=f"Direct vector search completed. Found {len(candidates)} matching candidates based on semantic similarity to your job description.",
            total_found=len(candidates),
            query_time_seconds=round(query_time, 2),
        )

    except Exception as e:
        logger.exception(f"❌ Error in direct search: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail}
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions."""
    logger.exception(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)}
    )


# Main entry point
def main():
    """Run the FastAPI server."""
    import argparse

    parser = argparse.ArgumentParser(description="Agentic HR API Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")

    args = parser.parse_args()

    print("="*70)
    print("🚀 Agentic HR Recruitment API Server")
    print("="*70)
    print(f"\n📍 Server: http://{args.host}:{args.port}")
    print(f"📚 API Docs: http://{args.host}:{args.port}/docs")
    print(f"🔍 Health Check: http://{args.host}:{args.port}/health")
    print("\n" + "="*70 + "\n")

    uvicorn.run(
        "api_server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
