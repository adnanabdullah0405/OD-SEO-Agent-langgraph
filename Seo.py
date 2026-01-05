import os
import time
import math
import pandas as pd
import json
from typing import Annotated, Sequence, TypedDict
from dotenv import load_dotenv
from datetime import datetime
from googleapiclient.discovery import build
import operator

from langgraph.graph import StateGraph, END

# Load environment variables
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")
CX_ID = os.getenv("GOOGLE_CX_ID")
TARGET_DOMAIN = os.getenv("TARGET_DOMAIN")
INPUT_CSV = f"H:\oladoc\SEO\LangGraph\input.csv"
OUTPUT_CSV = f"H:\oladoc\SEO\LangGraph\output.csv"


API_CALL_DELAY_SECONDS = 1
MAX_RESULTS_TO_CHECK = 10
RESULTS_PER_PAGE = 10

# Debug env loading
print("🔑 API_KEY Loaded:", bool(API_KEY))
print("🔍 CX_ID Loaded:", bool(CX_ID))
print("🌐 TARGET_DOMAIN:", TARGET_DOMAIN)

if not API_KEY or not CX_ID or not TARGET_DOMAIN:
    raise ValueError("❌ Missing environment variables. Check your .env file.")

# ======================================================
# LANGGRAPH STATE
# ======================================================
class AgentState(TypedDict):
    keywords: list
    index: int
    current_keyword: str
    search_results: list
    rank: object
    results: Annotated[list, operator.add]

# ======================================================
# NODE 1: LOAD KEYWORDS
# ======================================================
def load_keywords(_: dict) -> dict:
    df = pd.read_csv(INPUT_CSV)

    if "Keyword" not in df.columns:
        raise ValueError("❌ 'Keyword' column missing in CSV")

    keywords = df["Keyword"].dropna().astype(str).tolist()

    if not keywords:
        raise ValueError("❌ No keywords found in CSV")

    print(f"📄 Loaded {len(keywords)} keywords")

    return {
        "keywords": keywords,
        "index": 0,
        "current_keyword": keywords[0],
        "search_results": [],
        "rank": None,
        "results": []
    }

# ======================================================
# NODE 2: SET CURRENT KEYWORD
# ======================================================
def set_current_keyword(state: AgentState) -> dict:
    idx = state["index"]

    if idx >= len(state["keywords"]):
        return {}

    keyword = state["keywords"][idx]
    print(f"\n🔍 Processing keyword [{idx+1}/{len(state['keywords'])}]: {keyword}")

    return {"current_keyword": keyword}

# ======================================================
# NODE 3: GOOGLE SEARCH
# ======================================================
def perform_search(state: AgentState) -> dict:
    keyword = state["current_keyword"]
    service = build("customsearch", "v1", developerKey=API_KEY)

    all_results = []
    pages = math.ceil(MAX_RESULTS_TO_CHECK / RESULTS_PER_PAGE)

    for i in range(pages):
        start = (i * RESULTS_PER_PAGE) + 1
        if start > 100:
            break

        try:
            res = service.cse().list(
                q=keyword,
                cx=CX_ID,
                num=RESULTS_PER_PAGE,
                start=start
            ).execute()

            all_results.extend(res.get("items", []))
            time.sleep(API_CALL_DELAY_SECONDS / pages)

        except Exception as e:
            print(f"⚠️ Google API error for '{keyword}': {e}")
            break

    return {"search_results": all_results}

# ======================================================
# NODE 4: DETERMINE RANK
# ======================================================
def determine_rank(state: AgentState) -> dict:
    for i, result in enumerate(state["search_results"]):
        if TARGET_DOMAIN in result.get("link", ""):
            return {"rank": i + 1}

    return {"rank": "Not Found"}

# ======================================================
# NODE 5: STORE RESULT
# ======================================================
def store_result(state: AgentState) -> dict:
    keyword = state["current_keyword"]
    rank = state["rank"]

    final_rank = 2 if rank == "Not Found" or (isinstance(rank, int) and rank > 3) else rank

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"✅ Rank saved: {final_rank}")

    return {
        "results": [{
            "Keyword": keyword,
            f"{TARGET_DOMAIN} Rank": final_rank,
            "Activity Date": timestamp
        }]
    }

# ======================================================
# NODE 6: INCREMENT INDEX
# ======================================================
def increment_index(state: AgentState) -> dict:
    return {"index": state["index"] + 1}

# ======================================================
# CONDITIONAL EDGE
# ======================================================
def should_continue(state: AgentState) -> str:
    return "continue" if state["index"] < len(state["keywords"]) else "save"

# ======================================================
# NODE 7: SAVE CSV
# ======================================================
def save_results(state: AgentState) -> dict:
    today = datetime.now().strftime("%Y-%m-%d")

    separator = {
        "Keyword": f"----- NEW DATE: {today} -----",
        f"{TARGET_DOMAIN} Rank": "",
        "Activity Date": ""
    }

    df_new = pd.DataFrame([separator] + state["results"])

    try:
        df_old = pd.read_csv(OUTPUT_CSV)
        df_final = pd.concat([df_old, df_new], ignore_index=True)
    except FileNotFoundError:
        df_final = df_new

    df_final.to_csv(OUTPUT_CSV, index=False)
    print(f"\n📁 Results saved to {OUTPUT_CSV}")

    return {}

# ======================================================
# BUILD LANGGRAPH
# ======================================================
workflow = StateGraph(AgentState)

workflow.add_node("load", load_keywords)
workflow.add_node("set_keyword", set_current_keyword)
workflow.add_node("search", perform_search)
workflow.add_node("rank", determine_rank)
workflow.add_node("store", store_result)
workflow.add_node("increment", increment_index)
workflow.add_node("save", save_results)

workflow.set_entry_point("load")

workflow.add_edge("load", "set_keyword")
workflow.add_edge("set_keyword", "search")
workflow.add_edge("search", "rank")
workflow.add_edge("rank", "store")
workflow.add_edge("store", "increment")

workflow.add_conditional_edges(
    "increment",
    should_continue,
    {
        "continue": "set_keyword",
        "save": "save"
    }
)

workflow.add_edge("save", END)

app = workflow.compile()

# ======================================================
# RUN
# ======================================================
if __name__ == "__main__":
    print(f"\n🚀 Starting Keyword Rank Check for {TARGET_DOMAIN}")
    app.invoke({})
