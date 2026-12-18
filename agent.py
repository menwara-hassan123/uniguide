"""
Step 6: The agent loop (written by hand, no agent framework).

1. Send the conversation + the tool declarations to Gemini.
2. If Gemini asks for a tool -> run it in Python -> send the result back.
3. Repeat until Gemini answers with normal text.
"""
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

from tools import TOOL_DECLARATIONS, run_tool

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite")
MAX_TOOL_ROUNDS = 5     # safety limit, so the loop can never run forever

DEFAULT_SYSTEM_PROMPT = """You are Emma, a friendly and professional Academic Advisor at Northstar University.

How you work:
- Help students with academic policies, course information, prerequisites, and study plans.
- Use clear, simple, supportive language. Keep answers short.
- If the student's request is ambiguous, ask one short clarifying question.
- Remember details the student already gave you in this conversation (name, year, courses).

Tools:
- For ANY university-specific fact (policies, attendance, registration, courses, credits,
  prerequisites, contacts), call search_university_docs first. Never answer these from memory.
- To calculate a GPA, call calculate_gpa. Do not do the math yourself.
- Greetings and small talk need no tool.

Grounding rules:
- Answer university questions ONLY from the text returned by search_university_docs.
- Never invent policies, prerequisites, course credits, or registration rules.
- If the returned text does not contain the answer, say the information was not found in
  the uploaded document and suggest contacting the Academic Advising Office
  (Student Affairs, Building A, Room 105).
- At the end of a document-based answer, add a line: "Source: <document name> – <section>".
"""


def to_gemini_contents(messages):
    """Convert our message list [{'role': 'user'|'assistant', 'content': '...'}]
    to Gemini's format. Gemini calls the assistant role 'model'."""
    contents = []
    for m in messages:
        if m["role"] == "system":
            continue                      # the system prompt is sent separately
        role = "model" if m["role"] == "assistant" else "user"
        contents.append(types.Content(role=role, parts=[types.Part(text=m["content"])]))
    return contents


def run_agent(messages, system_prompt=DEFAULT_SYSTEM_PROMPT,
              temperature=0.3, max_tokens=1024):
    """messages: the whole conversation (the last one is the new student message).
    Returns: {'answer': str, 'tool_calls': [...], 'sources': [...]}"""
    contents = to_gemini_contents(messages)
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=temperature,
        max_output_tokens=max_tokens,
        tools=[types.Tool(function_declarations=TOOL_DECLARATIONS)],
        # We run the tools ourselves, so the SDK must not run anything automatically
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    tool_calls = []      # a log of what the agent did (shown in the app)
    sources = []         # (document, section) pairs used for the answer

    for _ in range(MAX_TOOL_ROUNDS):
        response = client.models.generate_content(
            model=CHAT_MODEL, contents=contents, config=config)

        # ---- Case 1: the model answered with text -> we are done ----
        if not response.function_calls:
            answer = response.text or "Sorry, I could not produce an answer. Please try again."
            return {"answer": answer, "tool_calls": tool_calls, "sources": sources}

        # ---- Case 2: the model asked for one or more tools ----
        # Keep the model's request in the history (Gemini needs to see it next round)
        contents.append(response.candidates[0].content)

        result_parts = []
        for call in response.function_calls:
            args = dict(call.args or {})
            result = run_tool(call.name, args)
            tool_calls.append({"name": call.name, "args": args, "result": result})

            # Remember the sources returned by the search tool
            if call.name == "search_university_docs" and result.get("found"):
                for r in result["results"]:
                    pair = (r["source"], r["section"])
                    if pair not in sources:
                        sources.append(pair)

            result_parts.append(types.Part.from_function_response(
                name=call.name, response=result))

        # Send all tool results back to the model in one message
        contents.append(types.Content(role="user", parts=result_parts))

    return {"answer": "Sorry, this request needed too many steps. Please rephrase it.",
            "tool_calls": tool_calls, "sources": sources}


# Quick test in the terminal: python agent.py   (type 'exit' to stop)
if __name__ == "__main__":
    history = []
    while True:
        user_text = input("\nYou: ").strip()
        if user_text.lower() in ("exit", "quit"):
            break
        history.append({"role": "user", "content": user_text})
        out = run_agent(history)
        for t in out["tool_calls"]:
            print(f"   [tool] {t['name']}({t['args']})")
        print("Emma:", out["answer"])
        history.append({"role": "assistant", "content": out["answer"]})