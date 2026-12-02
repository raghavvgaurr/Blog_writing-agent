# Blog Writing Agent

A LangGraph pipeline that turns a single topic into a structured, researched blog post saved as Markdown. It runs on a local LLM through Ollama and optionally uses Tavily for web research.

## How it works

1. **Router**: decides whether web research is needed (research preference: automatic, always, or never).
2. **Research** (conditional): runs the search queries through Tavily and turns the raw results into de-duplicated evidence items keyed by URL.
3. **Orchestrator**: asks the LLM for a structured plan with a blog title, audience, tone, blog kind, and 5-9 sections, each with a goal, bullets and a target word count.
4. **Fan-out**: dispatches one worker per planned section using LangGraph Send.
5. **Workers** (parallel): one LLM call per section, written as Markdown.
6. **Reducer**: sorts the sections, joins them under the blog title, and writes the final Markdown file.

## Stack

Python, LangGraph, LangChain, Ollama (default model llama3.2:1b), Tavily, Pydantic, Streamlit.

## Streamlit app (Blog Research Studio)

streamlit_app.py wraps the pipeline in a UI:

- Topic input, writing model selector (llama3.2:1b, phi3, qwen2.5:3b, gemma3:1b), research approach, and number of section writers running at once (1-3).
- Live progress log while the pipeline runs.
- Tabs for the finished draft, outline, research sources and run timeline, plus a Markdown download button.

## Setup

Requires Python 3.14+ (see pyproject.toml) and Ollama installed and running.

    uv sync
    ollama pull llama3.2:1b

Create a .env file with your Tavily key (needed for web research):

    TAVILY_API_KEY=your_key_here

Run the app:

    streamlit run streamlit_app.py

## Files

- blog_research.py: the research, planning and parallel writing pipeline.
- streamlit_app.py: Streamlit UI.
