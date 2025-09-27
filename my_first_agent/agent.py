from google.adk.agents import Agent

import arxiv
import json
import os
from typing import List
from google.adk.models.lite_llm import LiteLlm

# 用相对路径指向数据目录，目录名改为 _data，避免被 ADK 识别为“应用”
PAPER_DIR = os.path.join(os.path.dirname(__file__), "_data")
os.makedirs(PAPER_DIR, exist_ok=True)

def search_papers(topic: str, max_results: int = 5) -> List[str]:
    """
    Search for papers on arXiv based on a topic and store their information.
    """
    client = arxiv.Client()
    search = arxiv.Search(
        query=topic,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance
    )
    papers = client.results(search)

    path = os.path.join(PAPER_DIR, topic.lower().replace(" ", "_"))
    os.makedirs(path, exist_ok=True)
    file_path = os.path.join(path, "papers_info.json")

    try:
        with open(file_path, "r", encoding="utf-8") as json_file:
            papers_info = json.load(json_file)
    except (FileNotFoundError, json.JSONDecodeError):
        papers_info = {}

    paper_ids = []
    for paper in papers:
        pid = paper.get_short_id()
        paper_ids.append(pid)
        papers_info[pid] = {
            "title": paper.title,
            "authors": [author.name for author in paper.authors],
            "summary": paper.summary,
            "pdf_url": paper.pdf_url,
            "published": str(paper.published.date()) if paper.published else ""
        }

    with open(file_path, "w", encoding="utf-8") as json_file:
        json.dump(papers_info, json_file, ensure_ascii=False, indent=2)

    print(f"Results are saved in: {file_path}")
    return paper_ids

def extract_info(paper_id: str) -> str:
    """
    Search for information about a specific paper across all topic directories.
    """
    for item in os.listdir(PAPER_DIR):
        item_path = os.path.join(PAPER_DIR, item)
        if os.path.isdir(item_path):
            file_path = os.path.join(item_path, "papers_info.json")
            if os.path.isfile(file_path):
                try:
                    with open(file_path, "r", encoding="utf-8") as json_file:
                        papers_info = json.load(json_file)
                    if paper_id in papers_info:
                        return json.dumps(papers_info[paper_id], ensure_ascii=False, indent=2)
                except (FileNotFoundError, json.JSONDecodeError) as e:
                    print(f"Error reading {file_path}: {str(e)}")
                    continue
    return f"There's no saved information related to paper {paper_id}."

use_model = "deepseek"
if use_model == "deepseek":
    model = LiteLlm(model="deepseek/deepseek-chat")
elif use_model == "gpt-4o":
    model = LiteLlm(model="azure/gpt-4o")
else:
    model = LiteLlm(model="openai/gpt-4o-mini")

root_agent = Agent(
    name="search_papers_agent",
    model=model,
    description="Agent to answer questions about the papers.",
    instruction="You are a helpful agent who can answer user questions about the papers.",
    tools=[search_papers, extract_info],
)

# 便于 ADK 扫描
agent = root_agent