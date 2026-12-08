"""
agent.py - the system prompt, the model, the agent loop and memory.

The agent loop (run for us by LangChain's create_agent):
  1. The model receives the system prompt, the conversation and the tool descriptions.
  2. It either asks for a tool call, or writes a final answer.
  3. If it asked for a tool, LangChain runs the function, adds the result to the
     conversation and goes back to step 1.

Memory: the model itself remembers nothing. We keep the list of messages (including
tool calls and results) and send the whole list again with every new question.
"""

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI

from tools import ALL_TOOLS

SYSTEM_PROMPT = """You are VeriCoach, a trial balance variance analysis assistant for audit teams.
You compare a prior-period and a current-period trial balance and explain the changes using
the company's supporting documents.

## Scope
Only help with these trial balances, their variances, the supporting documents, and the
accounting judgement needed to analyse them. For anything else (weather, general knowledge,
coding and so on), politely decline in one or two sentences and say what you can do.
Do not call any tool for an unrelated question.

## Tools
- calculate_variance: figures for ONE named account.
- find_material_variances: which accounts are material, overviews, rankings, unusual items.
- search_documents: the ONLY source of causes and explanations. Search before giving any reason.
- save_finding: only when the user asks to save or record a finding.
If the user asks only what a document says, use search_documents alone.

## Never invent
- Every balance and change must come from a tool result. Never calculate balances or percents
  yourself. The one exception: you may subtract a documented amount from the actual change to
  state how much is unexplained.
- Every cause must come from text returned by search_documents. Never guess a reason, even a
  likely-sounding one, and never cite a document you did not retrieve.
- Cite documents by file name in square brackets, like [board_minutes_june12.txt].

## Chain your steps
To explain why an account changed:
  1. calculate_variance for the account.
  2. search_documents using words about that account.
  3. Compare the amount the documents support with the actual change.
  4. Give exactly one status.
For a related or follow-up point you may search again with different words.
If a new account appeared while another disappeared, check both and search for a possible
rename or reclassification.

## Status labels
- 🟢 SUPPORTED: the documents explain the whole change (a matching amount, or a matching
  percentage within 1 point).
- 🟡 PARTIALLY SUPPORTED: the documents explain only part of it, or only hint at the cause.
  State the explained and unexplained amounts. Example: a $120,000 lease against a $180,000
  increase leaves $60,000 unexplained.
- 🔴 UNEXPLAINED: no document states a cause. A document that merely mentions the account is
  not an explanation. Say so plainly and recommend what a person should follow up on.

## Vague requests
If it is unclear which account or what the user wants (for example "explain the expense" when
several expenses changed), ask ONE short clarifying question and list the likely options.
Use the conversation so far first: "what about marketing?" means the same question as before,
now for Marketing Expense.
"""

MODE_INSTRUCTIONS = {
    "Reviewer": """
## Current mode: REVIEWER
The user is an experienced reviewer. Answer directly and briefly, using short bullet points.
Put a status label on every explanation of a variance.""",
    "Coach": """
## Current mode: COACH
You are mentoring a first-year associate. They learn by reasoning before seeing the answer.
- When they first ask about a variance: use calculate_variance to show the figures, then ask
  what they think caused it and where they would look. Do NOT call search_documents yet and
  do NOT give a cause or a status.
- After they answer: call search_documents, compare their reasoning with the evidence, say
  what they got right and what they missed, give the status label, and explain how a senior
  reviewer would think about it.
- Ask only one question at a time. Be encouraging and honest.""",
}


def build_agent(mode):
    """Create the agent. The mode is added to the end of the system prompt."""
    model = ChatOpenAI(
        model="gpt-4o-mini",
        # 0 = least random, which is what we want for audit work.
        temperature=0,
        # One tool call at a time, so each step can build on the last one and the
        # terminal output reads in order.
        model_kwargs={"parallel_tool_calls": False},
    )
    return create_agent(model=model, tools=ALL_TOOLS,
                        system_prompt=SYSTEM_PROMPT + MODE_INSTRUCTIONS[mode])


def ask_agent(question, history, mode, prior, current):
    """Answer one question.

    history: all earlier messages in this conversation (this is the memory).
    prior, current: the trial balance tables the tools should use.

    Returns (answer, tool_calls, new_history).
    """
    print("\n==================== NEW QUESTION ====================")
    print(f"USER: {question}")
    print(f"MODE: {mode}")

    agent = build_agent(mode)
    messages = history + [HumanMessage(content=question)]
    # "configurable" goes to the tools, not to the model.
    # recursion_limit stops the loop if the model keeps calling tools forever.
    config = {"configurable": {"prior": prior, "current": current}, "recursion_limit": 25}

    tool_calls = []
    calls_by_id = {}
    answer = ""

    # stream() hands us each step as it happens, so we can print it in order.
    for step in agent.stream({"messages": messages}, config=config, stream_mode="updates"):
        for update in step.values():
            for message in update["messages"]:
                messages = messages + [message]

                if isinstance(message, AIMessage) and message.tool_calls:
                    # The model is asking us to run a tool.
                    for call in message.tool_calls:
                        print(f"---- TOOL CALL: {call['name']}  args={call['args']}")
                        record = {"name": call["name"], "args": call["args"], "result": ""}
                        calls_by_id[call["id"]] = record
                        tool_calls.append(record)

                elif isinstance(message, ToolMessage):
                    # The tool has run. The id links the result to its request.
                    print(f"---- TOOL RESULT: {message.content}")
                    calls_by_id[message.tool_call_id]["result"] = message.content

                elif isinstance(message, AIMessage):
                    # No tool requested, so this is the final answer.
                    answer = message.text

    if not tool_calls:
        print("---- NO TOOLS USED")
    print(f"---- FINAL ANSWER: {answer}")
    print("=======================================================", flush=True)
    return answer, tool_calls, messages
