from typing import TypedDict
from langgraph.graph import StateGraph, START, END

# reuse the agents you already built
from agent import (router_agent, rewriter_agent, retrieve, grader_agent,
                   answer_from_papers, answer_directly, checker_agent)

MAX_TRIES = 2


# ---------- STATE: the shared notebook every node reads and writes ----------
class State(TypedDict, total=False):
    question: str
    route: str
    search_query: str
    attempts: int
    chunks: list
    sources: list
    keep: list
    good_chunks: list
    final_sources: list
    answer: str
    supported: bool


# ---------- NODES: one box in the graph each ----------
def router_node(state):
    route = router_agent(state["question"])
    print(f"[Router] decision: {route}")
    return {"route": route, "attempts": 0}

def direct_node(state):
    return {"answer": answer_directly(state["question"]), "final_sources": []}

def rewriter_node(state):
    failed = state.get("search_query") if state.get("attempts", 0) > 0 else None
    query = rewriter_agent(state["question"], failed_query=failed)
    label = "retry query" if failed else "search query"
    print(f"[Rewriter] {label}: {query}")
    return {"search_query": query, "attempts": state.get("attempts", 0) + 1}

def retriever_node(state):
    chunks, sources = retrieve(state["search_query"])
    return {"chunks": chunks, "sources": sources}

def grader_node(state):
    keep = grader_agent(state["question"], state["chunks"])
    print(f"[Grader] relevant chunks: {len(keep)} of {len(state['chunks'])}")
    return {"keep": keep}

def generator_node(state):
    good_chunks = [state["chunks"][i] for i in state["keep"]]
    good_sources = [state["sources"][i] for i in state["keep"]]
    answer = answer_from_papers(state["question"], good_chunks, good_sources)
    return {"answer": answer, "good_chunks": good_chunks, "final_sources": good_sources}

def checker_node(state):
    supported = checker_agent(state["answer"], state["good_chunks"])
    print(f"[Checker] answer backed by papers: {'YES' if supported else 'NO'}")
    return {"supported": supported}

def give_up_node(state):
    return {"answer": "I couldn't find this in the papers, even after searching twice.",
            "final_sources": []}


# ---------- DECISIONS: which arrow to follow ----------
def after_router(state):
    return "direct_reply" if state["route"] == "DIRECT" else "rewriter"

def after_grader(state):
    if state["keep"]:
        return "generator"
    if state["attempts"] < MAX_TRIES:
        return "rewriter"
    return "give_up"


# ---------- BUILD THE GRAPH ----------
graph = StateGraph(State)
graph.add_node("router", router_node)
graph.add_node("direct_reply", direct_node)
graph.add_node("rewriter", rewriter_node)
graph.add_node("retriever", retriever_node)
graph.add_node("grader", grader_node)
graph.add_node("generator", generator_node)
graph.add_node("checker", checker_node)
graph.add_node("give_up", give_up_node)

graph.add_edge(START, "router")
graph.add_conditional_edges("router", after_router, ["direct_reply", "rewriter"])
graph.add_edge("rewriter", "retriever")
graph.add_edge("retriever", "grader")
graph.add_conditional_edges("grader", after_grader, ["generator", "rewriter", "give_up"])
graph.add_edge("generator", "checker")
graph.add_edge("checker", END)
graph.add_edge("direct_reply", END)
graph.add_edge("give_up", END)

app = graph.compile()


# ---------- RUN ----------
if __name__ == "__main__":
        while True:
            question = input("\nAsk a question (or type exit): ")
            if question.strip().lower() in ("exit", "quit"):
                break
            result = app.invoke({"question": question})
            print("\nAnswer:\n" + result["answer"])
            if result.get("supported") is False:
                print("\nNote: parts of this answer may not be fully backed by the papers.")
            if result.get("final_sources"):
                print("\nSources used:", ", ".join(sorted(set(result["final_sources"]))))