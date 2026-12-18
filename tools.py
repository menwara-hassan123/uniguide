"""
Step 5: The two tools of the agent.

Each tool has:
  1. A Python function that does the real work.
  2. A declaration (name, description, parameters) that we send to Gemini,
     so the model knows the tool exists and when to use it.
"""
from rag.retrieval import VectorStore

# The knowledge base. app.py fills it when a document is uploaded.
store = VectorStore()
store.load()      # load data/index.json if it already exists


# =============== Tool 1: search_university_docs ===============
def search_university_docs(query, top_k=4):
    if store.is_empty():
        return {"found": False,
                "message": "No university document has been uploaded yet."}

    results = store.search(query, top_k=top_k)
    return {
        "found": True,
        "results": [
            {"text": r["text"], "source": r["source"],
             "section": r["section"], "score": r["score"]}
            for r in results
        ],
    }


# =============== Tool 2: calculate_gpa ===============
def calculate_gpa(courses):
    """courses: [{'grade_points': 3.7, 'credits': 3}, ...]
    Formula from the student guide (section 6):
    GPA = sum(grade_points x credits) / total attempted credits"""
    if not courses:
        return {"error": "No courses were given."}

    total_points = 0.0
    total_credits = 0.0
    steps = []
    for c in courses:
        try:
            gp = float(c["grade_points"])
            cr = float(c["credits"])
        except (KeyError, TypeError, ValueError):
            return {"error": f"Invalid course data: {c}"}
        if not 0 <= gp <= 4:
            return {"error": f"Grade points must be between 0 and 4 (got {gp})."}
        if cr <= 0:
            return {"error": f"Credits must be more than 0 (got {cr})."}
        total_points += gp * cr
        total_credits += cr
        steps.append(f"({gp:g} x {cr:g})")

    gpa = round(total_points / total_credits, 2)
    return {
        "gpa": gpa,
        "total_credits": total_credits,
        "calculation": f"{' + '.join(steps)} = {total_points:g}  ->  {total_points:g} / {total_credits:g} = {gpa}",
    }


# =============== Declarations sent to Gemini ===============
TOOL_DECLARATIONS = [
    {
        "name": "search_university_docs",
        "description": (
            "Search the uploaded Northstar University documents. Use it for ANY "
            "university-specific question: policies, attendance, registration, "
            "courses, credits, prerequisites, study plans, contacts. "
            "Returns the most relevant text chunks with their source and section."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "query": {
                    "type": "STRING",
                    "description": "The search question in English, e.g. 'attendance requirement'.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "calculate_gpa",
        "description": (
            "Calculate a GPA on a 4.0 scale from each course's grade points and "
            "credit hours. Use it whenever the student asks to calculate a GPA."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "courses": {
                    "type": "ARRAY",
                    "description": "One item per course.",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "grade_points": {"type": "NUMBER", "description": "Grade points from 0 to 4, e.g. 3.7"},
                            "credits": {"type": "NUMBER", "description": "Credit hours, e.g. 3"},
                        },
                        "required": ["grade_points", "credits"],
                    },
                },
            },
            "required": ["courses"],
        },
    },
]

# Map tool name -> Python function (we never use eval on model output)
TOOL_FUNCTIONS = {
    "search_university_docs": search_university_docs,
    "calculate_gpa": calculate_gpa,
}


def run_tool(name, args):
    """Run the tool the model asked for and return its result as a dict."""
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        return {"error": f"Unknown tool: {name}"}
    try:
        return func(**args)
    except Exception as e:
        return {"error": f"Tool failed: {e}"}


# Quick test: python tools.py
if __name__ == "__main__":
    print(run_tool("calculate_gpa", {"courses": [
        {"grade_points": 3.7, "credits": 3},
        {"grade_points": 3.0, "credits": 3}]}))
    print(run_tool("calculate_gpa", {"courses": [{"grade_points": 5, "credits": 3}]}))
    res = run_tool("search_university_docs", {"query": "attendance requirement"})
    if res["found"]:
        for r in res["results"]:
            print(r["score"], r["section"])
    else:
        print(res)