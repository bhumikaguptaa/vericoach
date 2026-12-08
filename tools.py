"""
tools.py - the four tools the agent can call, plus the pandas helpers behind them.

The LLM reads each tool's docstring to decide when to call it, so the docstrings
are instructions to the model as much as notes for us.

Every tool returns a string, even when something goes wrong. An error message lets
the model correct itself or tell the user; an exception would crash the app.

The "config" argument is filled in by LangChain, not by the model. We use it to
hand each tool the trial balances this user uploaded in the app.
"""

import csv
import os
from datetime import datetime

import pandas as pd
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

import rag

DATA_FOLDER = os.path.join(os.path.dirname(__file__), "data")
FINDINGS_FILE = os.path.join(DATA_FOLDER, "findings.csv")

# Default materiality: a change must pass BOTH to count as material.
DOLLAR_THRESHOLD = 25000
PERCENT_THRESHOLD = 10

VALID_STATUSES = ["SUPPORTED", "PARTIALLY SUPPORTED", "UNEXPLAINED"]


# ---------------------------------------------------------------- helpers

def read_trial_balance(source):
    """Read one trial balance (file path or uploaded file) and check it is usable."""
    table = pd.read_csv(source, thousands=",")
    if "Account" not in table.columns or "Balance" not in table.columns:
        raise ValueError("A trial balance needs the columns 'Account' and 'Balance'.")

    table = table[["Account", "Balance"]].dropna(subset=["Account"])
    table["Account"] = table["Account"].astype(str).str.strip()
    table["Balance"] = pd.to_numeric(table["Balance"], errors="coerce")

    if table["Balance"].isna().any():
        raise ValueError("Every account needs a numeric balance (no text or blanks).")
    if table["Account"].duplicated().any():
        raise ValueError("Each account may appear only once in a trial balance.")
    return table


def load_trial_balances(prior_file=None, current_file=None):
    """Use the uploaded files if given, otherwise the sample CSVs in data/."""
    prior = read_trial_balance(prior_file or os.path.join(DATA_FOLDER, "prior_tb.csv"))
    current = read_trial_balance(current_file or os.path.join(DATA_FOLDER, "current_tb.csv"))
    return prior, current


def build_variance_table(prior, current,
                         dollar_threshold=DOLLAR_THRESHOLD,
                         percent_threshold=PERCENT_THRESHOLD):
    """Match accounts across both periods and compute the changes and flags."""
    # "outer" keeps accounts that exist in only one period (new or missing).
    merged = pd.merge(prior, current, on="Account", how="outer",
                      suffixes=(" Prior", " Current"))

    rows = []
    for _, row in merged.iterrows():
        is_new = pd.isna(row["Balance Prior"])
        is_missing = pd.isna(row["Balance Current"])
        before = 0 if is_new else row["Balance Prior"]
        after = 0 if is_missing else row["Balance Current"]
        change = after - before
        # abs() keeps the sign of the percent the same as the sign of the change.
        # A new account has no starting point, so it has no percent.
        percent = None if before == 0 else change / abs(before) * 100

        flags = []
        if is_new:
            flags.append("New account")
        if is_missing:
            flags.append("Missing in current")
        if before * after < 0:
            flags.append("Sign flip")
        if abs(change) >= dollar_threshold and (percent is None or abs(percent) >= percent_threshold):
            flags.append("Material")

        rows.append({"Account": row["Account"], "Prior": before, "Current": after,
                     "$ Change": change, "% Change": percent, "Flags": ", ".join(flags)})

    table = pd.DataFrame(rows)
    # Biggest movements first, whether they went up or down.
    return table.sort_values("$ Change", key=abs, ascending=False).reset_index(drop=True)


def get_variance_table(config, dollar_threshold=DOLLAR_THRESHOLD,
                       percent_threshold=PERCENT_THRESHOLD):
    """Build the table from the balances passed in by the app (or the samples)."""
    settings = config.get("configurable", {})
    prior = settings.get("prior")
    current = settings.get("current")
    if prior is None or current is None:
        prior, current = load_trial_balances()
    return build_variance_table(prior, current, dollar_threshold, percent_threshold)


def find_account(table, account):
    """Return the row for an account (ignoring capital letters), or None."""
    matches = table[table["Account"].str.lower() == account.strip().lower()]
    return None if matches.empty else matches.iloc[0]


def unknown_account_message(table, account):
    return (f"Error: there is no account called '{account}'. "
            f"Valid accounts are: {', '.join(sorted(table['Account']))}.")


def money(amount):
    sign = "-" if amount < 0 else ""
    return f"{sign}${abs(amount):,.0f}"


def describe_row(row):
    """One account as a sentence the model can quote."""
    percent = "n/a" if pd.isna(row["% Change"]) else f"{row['% Change']:.1f}%"
    text = (f"{row['Account']}: prior {money(row['Prior'])}, current {money(row['Current'])}, "
            f"change {money(row['$ Change'])} ({percent})")
    # Revenue is stored as a negative (credit) number, so "-420,000" really means
    # revenue went UP. We spell that out so the model does not get it backwards.
    if row["Prior"] < 0 and row["Current"] < 0:
        direction = "INCREASED" if row["$ Change"] < 0 else "DECREASED"
        text += (f". Credit balance: the account {direction} by {money(abs(row['$ Change']))} "
                 f"({abs(row['% Change']):.1f}%)")
    if row["Flags"]:
        text += f" [{row['Flags']}]"
    return text


# ---------------------------------------------------------------- tools

@tool
def calculate_variance(account: str, config: RunnableConfig) -> str:
    """Get the prior balance, current balance, dollar change and percent change for ONE account.

    Use when: the user asks about a specific account (how much it changed, or why).
    Always use this instead of doing arithmetic yourself.
    Do NOT use when: the user wants a list or ranking of many accounts (use
    find_material_variances), or asks only what a document says (use search_documents).

    Args:
        account: the account name, for example "Rent Expense".
    """
    try:
        table = get_variance_table(config)
        row = find_account(table, account)
        if row is None:
            return unknown_account_message(table, account)
        return describe_row(row)
    except Exception as error:
        return f"Error: could not calculate the variance. {error}"


@tool
def find_material_variances(config: RunnableConfig,
                            dollar_threshold: float = DOLLAR_THRESHOLD,
                            percent_threshold: float = PERCENT_THRESHOLD) -> str:
    """List every account that changed by at least BOTH thresholds, largest first.
    Also lists sign flips and new or missing accounts.

    Use when: the user asks which accounts are material, what changed the most,
    wants an overview or summary, or gives their own materiality thresholds.
    Do NOT use when: the user asks about one named account (use calculate_variance),
    or wants to know the reason for a change (use search_documents).

    Args:
        dollar_threshold: minimum dollar change, default 25000.
        percent_threshold: minimum percent change, default 10 (meaning 10%).
    """
    try:
        if dollar_threshold < 0 or percent_threshold < 0:
            return "Error: thresholds must be zero or positive numbers."

        table = get_variance_table(config, dollar_threshold, percent_threshold)
        material = table[table["Flags"].str.contains("Material")]
        # Unusual items matter to an auditor even when they are small.
        unusual = table[(table["Flags"] != "") & ~table["Flags"].str.contains("Material")]

        lines = [f"Material accounts (at least {money(dollar_threshold)} AND {percent_threshold:g}%):"]
        lines += [f"- {describe_row(row)}" for _, row in material.iterrows()] or ["- none"]
        if not unusual.empty:
            lines.append("Below materiality but unusual:")
            lines += [f"- {describe_row(row)}" for _, row in unusual.iterrows()]
        return "\n".join(lines)
    except Exception as error:
        return f"Error: could not find material variances. {error}"


@tool
def search_documents(query: str) -> str:
    """Search the supporting documents (board minutes, contracts, memos, emails).

    Use when: you need the REASON for a variance, or the user asks what a document
    says. This is the only allowed source of explanations.
    Do NOT use when: you need balances or changes (use calculate_variance or
    find_material_variances), or the question is unrelated to the company's accounts.

    Args:
        query: business words describing the event, for example "warehouse lease rent",
            not only the account name.
    """
    try:
        if not query.strip():
            return "Error: the search query is empty. Describe what to look for."

        results = rag.retrieve(query)

        # Printed here (inside the RAG tool) so the terminal shows exactly what
        # was retrieved, including chunks that were rejected as too weak.
        print(f"---- RETRIEVED CHUNKS (k={rag.TOP_K}, minimum similarity {rag.MIN_SIMILARITY}):")
        for number, (document, score) in enumerate(results, start=1):
            note = "" if score >= rag.MIN_SIMILARITY else "  <- below minimum, not used"
            preview = " ".join(document.page_content.split())[:150]
            print(f"   [{number}] {document.metadata['source']} (similarity {score:.2f}){note}")
            print(f"       {preview}")

        useful = [document for document, score in results if score >= rag.MIN_SIMILARITY]
        if not useful:
            return ("No supporting document was found for this search. "
                    "Any variance this was meant to explain is UNEXPLAINED.")

        return "\n\n".join(f"[{document.metadata['source']}]\n{document.page_content}"
                           for document in useful)
    except Exception as error:
        return f"Error: the document search failed. {error}"


@tool
def save_finding(account: str, status: str, note: str, config: RunnableConfig) -> str:
    """Save a verified finding to the findings file for the audit team.

    Use when: the user asks to save, record or log a finding.
    Do NOT use when: the user has only asked a question, or you have not yet
    checked the variance and searched the documents.

    Args:
        account: the account name.
        status: exactly SUPPORTED, PARTIALLY SUPPORTED or UNEXPLAINED.
        note: short explanation including the document cited and any unexplained amount.
    """
    try:
        table = get_variance_table(config)
        row = find_account(table, account)
        if row is None:
            return unknown_account_message(table, account)

        status = status.strip().upper()
        if status not in VALID_STATUSES:
            return f"Error: status must be one of: {', '.join(VALID_STATUSES)}."
        if not note.strip():
            return "Error: the note is empty. Explain the evidence for this status."

        file_is_new = not os.path.exists(FINDINGS_FILE)
        with open(FINDINGS_FILE, "a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if file_is_new:
                writer.writerow(["Saved at", "Account", "$ Change", "Status", "Note"])
            writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), row["Account"],
                             f"{row['$ Change']:.0f}", status, note.strip()])
        return f"Saved finding for {row['Account']} with status {status}."
    except Exception as error:
        return f"Error: could not save the finding. {error}"


ALL_TOOLS = [calculate_variance, find_material_variances, search_documents, save_finding]
