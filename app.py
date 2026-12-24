import os
from datetime import date

# Turn off CrewAI's background tracking (must be set before importing crewai)
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["CREWAI_TRACING_ENABLED"] = "false"

import streamlit as st
from crewai import LLM, Agent, Crew, Task
from crewai.tools import tool
from ddgs import DDGS


@tool("web_search")
def web_search(query: str) -> str:
    """Search the web with DuckDuckGo. Input is a short search query."""
    try:
        results = DDGS().text(query, max_results=4)
    except Exception as error:
        return f"Search failed: {error}"
    if not results:
        return "No results found."
    # Keep results short so we stay inside Groq's free limits
    return "\n\n".join(
        f"Title: {r['title']}\nURL: {r['href']}\nSummary: {r['body'][:300]}"
        for r in results
    )


def run_research(topic: str, api_key: str) -> str:
    llm = LLM(
        model="groq/openai/gpt-oss-120b",
        api_key=api_key,
        temperature=0.3,
        max_tokens=3000,
        reasoning_effort="low",
    )

    researcher = Agent(
        role="Research Analyst",
        goal="Research a topic on the web and write an accurate report",
        backstory="You are a careful researcher who only reports what your sources support.",
        tools=[web_search],
        llm=llm,
        max_iter=5,
        max_rpm=8,
        verbose=True,
    )

    task = Task(
        description=(
            "Today's date is {today}. Research this topic: {topic}\n"
            "Use the web_search tool 2 or 3 times, then write the report. "
            "Use only facts and URLs found in the search results."
        ),
        expected_output=(
            "A Markdown report of about 500 words with: Title, Introduction, "
            "Key Findings, Conclusion, and Sources (with URLs)."
        ),
        agent=researcher,
    )

    crew = Crew(agents=[researcher], tasks=[task])
    result = crew.kickoff(inputs={"topic": topic, "today": str(date.today())})
    return result.raw


st.set_page_config(page_title="AI Research Agent", page_icon="🔎")
st.title("🔎 AI Research Agent")
st.write("Enter a topic. The agent will search the web and write a report.")

try:
    api_key = st.secrets["GROQ_API_KEY"]
except Exception:
    st.error("GROQ_API_KEY is missing. Add it in your app's Settings → Secrets.")
    st.stop()

topic = st.text_input("Research topic", placeholder="e.g. AI in healthcare")

if st.button("Generate report", type="primary"):
    if not topic.strip():
        st.warning("Please enter a topic first.")
    else:
        with st.spinner("Researching... this can take a minute or two."):
            try:
                st.session_state["report"] = run_research(topic.strip(), api_key)
            except Exception as error:
                st.session_state.pop("report", None)
                st.error(f"Something went wrong: {error}")

if "report" in st.session_state:
    st.markdown(st.session_state["report"])
    st.download_button("Download report", st.session_state["report"], "report.md")
