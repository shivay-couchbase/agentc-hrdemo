# Agentic HR Recruitment System with Agent Catalog

An AI-powered HR recruitment system using Agent Catalog, Couchbase vector search, and AI services. This system demonstrates agentic RAG patterns for intelligent candidate matching based on job descriptions.

## Overview

This implementation follows the Agent Catalog hotel search tutorial pattern but applies it to HR recruitment:

- **Resume Ingestion**: Automatically parses PDF resumes using LLM analysis
- **Vector Embeddings**: Generates semantic embeddings for candidate profiles
- **Agentic Search**: LangChain ReAct agent processes job descriptions and finds matching candidates
- **Intelligent Matching**: Combines vector similarity with LLM reasoning for better matches

## Architecture

```
Job Description → LangChain Agent → Tool Selection → Vector Search → Ranked Candidates
                       ↓                                    ↓
                  Reasoning Loop                    Couchbase + AI Services
```

### Components

1. **Agent Catalog Integration**
   - Tool discovery and management
   - Prompt template management
   - Reusable agent components

2. **Couchbase Vector Store**
   - Stores candidate profiles with embeddings
   - Performs semantic similarity search
   - Scales to large candidate databases

3. **AI Services**
   - **Priority 1**: Capella AI (embeddings + LLM)
   - **Fallback**: OpenAI (embeddings + LLM)

4. **LangChain ReAct Agent**
   - Autonomous reasoning and action
   - Tool calling for candidate search
   - Explainable recommendations

## Directory Structure

```
agentic-hr-agent-catalog/
├── hr_agent_app.py              # Main application
├── prompts/
│   └── hr_recruiter_assistant.yaml   # Agent prompt template
├── tools/
│   └── search_candidates_vector.py   # Vector search tool
├── data/
│   └── resume_loader.py              # Resume ingestion logic
├── agentcatalog_index.json           # Couchbase index definition
├── .agentcignore                     # Agent Catalog ignore patterns
├── requirements.txt                  # Python dependencies
├── .env.example                      # Environment variables template
└── README.md                         # This file
```

## Setup

### 1. Install Dependencies

```bash
cd agentic-hr-agent-catalog
pip install -r requirements.txt

# Install Agent Catalog packages
pip install https://github.com/couchbaselabs/agent-catalog/releases/download/v0.2.5a3/agentc_core-0.2.5a3-py3-none-any.whl
pip install https://github.com/couchbaselabs/agent-catalog/releases/download/v0.2.5a3/agentc_cli-0.2.5a3-py3-none-any.whl
pip install https://github.com/couchbaselabs/agent-catalog/releases/download/v0.2.5a3/agentc-0.2.5a3-py3-none-any.whl
pip install https://github.com/couchbaselabs/agent-catalog/releases/download/v0.2.5a3/agentc_langchain-0.2.5a3-py3-none-any.whl
```

### 2. Configure Environment

Create a `.env` file based on `.env.example`:

```bash
cp .env.example .env
# Edit .env with your credentials
```

Required configuration:
- Couchbase connection details
- Capella AI or OpenAI API keys
- Resume directory path

### 3. Prepare Resume Data

Place PDF resumes in the `resumes/` directory:

```bash
mkdir -p resumes
# Copy your resume PDFs to resumes/
```

### 4. Initialize Agent Catalog

```bash
# Initialize git (required for Agent Catalog)
git init
git add .
git commit -m "initial commit"

# Initialize Agent Catalog
agentc init

# Index tools and prompts
agentc index tools/
agentc index prompts/

# Publish to catalog
agentc publish
```

## Usage

### Run the HR Agent

```bash
python hr_agent_app.py
```

This will:
1. Connect to Couchbase
2. Setup vector search index
3. Ingest resumes (if collection is empty)
4. Create LangChain agent
5. Run example job matching queries

### Custom Job Matching

Modify the `job_descriptions` list in `hr_agent_app.py` or create your own:

```python
job_description = """
We're looking for a Senior Data Engineer with:
- 5+ years Python experience
- Strong SQL and database design
- Experience with Apache Spark
- Cloud platform knowledge (AWS/Azure/GCP)
"""

result = run_job_matching(job_description, agent)
print(result)
```

## How It Works

### 1. Resume Ingestion

```python
# Extract text from PDF
resume_text = extract_text_from_pdf("resume.pdf")

# Analyze with LLM
candidate_data = analyze_resume_with_llm(resume_text, llm)

# Generate embeddings
embedding = embeddings.embed_query(candidate_data["formatted_text"])

# Store in Couchbase
vector_store.add_texts([candidate_data["formatted_text"]], metadatas=[candidate_data])
```

### 2. Agent Processing

```
User: "Find candidates for Senior React Developer with 5+ years experience"
  ↓
Agent: [Reasoning] I need to search for React developers with experience
  ↓
Agent: [Action] Use search_candidates_vector tool
  ↓
Tool: Performs vector search in Couchbase
  ↓
Tool: Returns top 5 matching candidates
  ↓
Agent: [Reasoning] Analyze matches and provide recommendations
  ↓
Agent: [Final Answer] Ranked list with explanations
```

### 3. Vector Search

The `search_candidates_vector` tool:
1. Generates embedding for job description
2. Performs vector similarity search in Couchbase
3. Retrieves top candidate profiles
4. Formats results for agent reasoning

## Key Features

### LLM-Powered Resume Parsing

- Extracts structured data from unstructured resumes
- Identifies skills, experience, education
- Generates comprehensive candidate summaries

### Semantic Search

- Vector embeddings capture semantic meaning
- Finds candidates with similar skills/experience
- Goes beyond keyword matching

### Agentic Reasoning

- Agent autonomously decides when to search
- Provides explainable recommendations
- Can make multi-step reasoning chains

### Scalable Architecture

- Couchbase handles large candidate databases
- Vector search is highly performant
- Easy to add more tools and capabilities

## Comparison to Original System

| Feature | Original (agentic-hr-sourcing) | New (Agent Catalog) |
|---------|-------------------------------|---------------------|
| Search | Direct vector search | Agent-driven with reasoning |
| Tools | Monolithic functions | Modular Agent Catalog tools |
| Prompts | Hardcoded | Versioned YAML templates |
| Extensibility | Manual code changes | Add tools to catalog |
| Explainability | Score-based | Natural language reasoning |
| Framework | Custom implementation | Standard LangChain patterns |

## Advanced Usage

### Add Custom Tools

1. Create new tool in `tools/` directory:

```python
# tools/screen_candidates.py
def screen_candidates(candidates: List[Dict], criteria: Dict) -> str:
    """Screen candidates based on specific criteria."""
    # Implementation
    pass
```

2. Index the tool:

```bash
agentc index tools/screen_candidates.py
agentc publish
```

3. Agent automatically discovers and uses it!

### Customize Prompts

Edit `prompts/hr_recruiter_assistant.yaml` to change agent behavior:

```yaml
content: |
  You are an expert technical recruiter specializing in software engineering roles.
  Focus on technical skills match and coding experience.
  ...
```

Re-publish:

```bash
agentc publish
```

### Add Evaluation

Follow the hotel search tutorial's Phoenix evaluation pattern:

```python
# Add evaluation metrics
from phoenix.evals import QAEvaluator, RelevanceEvaluator

# Evaluate candidate recommendations
qa_results = llm_classify(
    data=evaluation_df,
    model=evaluator_llm,
    template=QA_PROMPT_TEMPLATE,
    rails=["correct", "incorrect"],
)
```

## Troubleshooting

### "Could not find tool" Error

```bash
# Re-index tools and prompts
agentc index tools/
agentc index prompts/
agentc publish
```

### Connection Errors

Check your `.env` file:
- Ensure CB_CONN_STRING is correct
- Verify credentials have proper permissions
- Test connection with `cbc ping`

### No Candidates Found

- Verify resumes are in `resumes/` directory
- Check collection has data: `SELECT COUNT(*) FROM \`bucket\`.\`scope\`.\`collection\``
- Ensure vector index is created

### LLM API Errors

- Check API keys are valid
- Verify API endpoint URLs
- Monitor rate limits

## Next Steps

1. **Add More Tools**
   - Resume screening tool
   - Interview scheduling tool
   - Email generation tool

2. **Enhance Agent**
   - Multi-stage filtering
   - Salary negotiation reasoning
   - Cultural fit analysis

3. **Add Evaluation**
   - Precision/recall metrics
   - User feedback loops
   - A/B testing different prompts

4. **Production Ready**
   - Add error handling
   - Implement caching
   - Add monitoring/observability

## References

- [Agent Catalog Documentation](https://github.com/couchbaselabs/agent-catalog)
- [LangChain ReAct Pattern](https://python.langchain.com/docs/modules/agents/agent_types/react)
- [Couchbase Vector Search](https://docs.couchbase.com/server/current/vector-search/vector-search.html)
- [Original Hotel Search Tutorial](../hotel_search_agent_tutorial.py)

## License

This project follows the same license as the parent repository.
