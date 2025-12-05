#!/bin/bash

# Setup script for Agent Catalog HR Recruitment System
# This script initializes the Agent Catalog environment

set -e

echo "========================================"
echo "Agent Catalog HR System Setup"
echo "========================================"
echo ""

# Check if we're in the right directory
if [ ! -f "hr_agent_app.py" ]; then
    echo "❌ Error: Please run this script from the agentic-hr-agent-catalog directory"
    exit 1
fi

# Check if .env file exists
if [ ! -f ".env" ]; then
    echo "📝 Creating .env file from template..."
    cp .env.example .env
    echo "✅ Created .env file"
    echo "⚠️  Please edit .env with your credentials before proceeding"
    echo ""
    read -p "Press Enter once you've configured .env..."
fi

# Check if resumes directory exists
if [ ! -d "resumes" ]; then
    echo "📁 Creating resumes directory..."
    mkdir -p resumes
    echo "✅ Created resumes directory"
    echo "⚠️  Please add your resume PDFs to the resumes/ directory"
    echo ""
fi

# Initialize git if not already initialized
if [ ! -d ".git" ]; then
    echo "🔧 Initializing git repository..."
    git init
    git config user.email "agent@example.com"
    git config user.name "Agent System"
    echo "✅ Git initialized"
fi

# Check if files are committed
if ! git rev-parse HEAD >/dev/null 2>&1; then
    echo "📦 Making initial commit..."
    git add .
    git commit -m "Initial commit for Agent Catalog HR system"
    echo "✅ Initial commit created"
fi

# Initialize Agent Catalog
echo "🤖 Initializing Agent Catalog..."
agentc init

# Index tools
echo "🔧 Indexing tools..."
agentc index tools/

# Index prompts
echo "📝 Indexing prompts..."
agentc index prompts/

# Publish to catalog
echo "📤 Publishing to Agent Catalog..."
agentc publish

echo ""
echo "========================================"
echo "✅ Setup Complete!"
echo "========================================"
echo ""
echo "Next steps:"
echo "1. Make sure resumes/ directory has PDF files"
echo "2. Verify .env configuration"
echo "3. Run: python hr_agent_app.py"
echo ""
