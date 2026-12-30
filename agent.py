
import os
import json
import re
from typing import TypedDict
from urllib.parse import urlparse, urlunparse

from dotenv import load_dotenv
from groq import Groq
from tavily import TavilyClient
from langgraph.graph import StateGraph, END


# ==========================================
# 1. CONFIGURATION
# ==========================================

load_dotenv()

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY .env file mein nahi mili.")

if not TAVILY_API_KEY:
    raise RuntimeError("TAVILY_API_KEY .env file mein nahi mili.")

llm = Groq(api_key=GROQ_API_KEY)
tavily = TavilyClient(api_key=TAVILY_API_KEY)


# ==========================================
# 2. SOURCE DOMAINS
# ==========================================

FIRST_PARTY_DOMAINS = {
    "openai.com",
    "google.com",
    "deepmind.google",
    "anthropic.com",
    "microsoft.com",
    "apple.com",
    "nvidia.com",
    "meta.com",
    "mistral.ai"
}


# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================

def clean(value, limit=1200):
    return re.sub(
        r"\s+",
        " ",
        str(value or "")
    ).strip()[:limit]


def get_domain(url):
    try:
        host = (urlparse(url).hostname or "").lower()

        return host[4:] if host.startswith("www.") else host

    except Exception:
        return ""


def canonical_url(url):
    """Remove tracking parameters and fragments."""

    try:
        p = urlparse(url)

        host = (p.hostname or "").lower()

        if host.startswith("www."):
            host = host[4:]

        path = p.path.rstrip("/") or "/"

        return urlunparse((
            p.scheme.lower() or "https",
            host,
            path,
            "",
            "",
            ""
        ))

    except Exception:
        return url


def source_label(url):
    domain = get_domain(url)

    if any(
        domain == d or domain.endswith("." + d)
        for d in FIRST_PARTY_DOMAINS
    ):
        return (
            "Possible first-party source; "
            "page relevance still needs checking"
        )

    return (
        "Other publisher; "
        "not automatically independent or reliable"
    )


# ==========================================
# 4. WEB SEARCH
# ==========================================

def web_search(query, max_results=5):

    try:
        response = tavily.search(
            query=clean(query, 350),
            search_depth="advanced",
            max_results=max_results,
            include_answer=False,
            include_raw_content=False
        )

        results = []
        seen = set()

        for item in response.get("results", []) or []:

            url = item.get("url") or ""

            key = canonical_url(url)

            if not url or key in seen:
                continue

            seen.add(key)

            results.append({
                "title": clean(
                    item.get("title") or "Untitled",
                    180
                ),

                "url": url,

                "domain": get_domain(url),

                "date": clean(
                    item.get("published_date")
                    or item.get("date")
                    or "Not provided",
                    60
                ),

                "content": clean(
                    item.get("content"),
                    850
                ),

                "classification": source_label(url)
            })

        return results

    except Exception as exc:

        print(
            f"Tavily search error: "
            f"{type(exc).__name__}: {clean(exc, 250)}"
        )

        return []


# ==========================================
# 5. PAGE EXTRACTION
# ==========================================

def extract_pages(urls):

    urls = list(
        dict.fromkeys(
            u for u in urls if u
        )
    )[:3]

    if not urls:
        return {}

    try:

        result = tavily.extract(
            urls=urls,
            format="text"
        )

        extracted = {}

        for item in result.get("results", []) or []:

            url = item.get("url") or ""

            body = clean(
                item.get("raw_content"),
                1300
            )

            if url and body:

                extracted[canonical_url(url)] = body

        return extracted

    except Exception as exc:

        print(
            f"Tavily extract note: "
            f"{type(exc).__name__}: {clean(exc, 200)}"
        )

        return {}


# ==========================================
# 6. SAFE JSON RESPONSE
# ==========================================

def ask_json(system_prompt, user_prompt, max_tokens=700):

    response = llm.chat.completions.create(

        model=MODEL,

        temperature=0,

        max_completion_tokens=max_tokens,

        response_format={
            "type": "json_object"
        },

        messages=[
            {
                "role": "system",
                "content": (
                    system_prompt
                    + "\nReturn a valid JSON object only. "
                    "Do not include Markdown or explanations."
                )
            },

            {
                "role": "user",
                "content": user_prompt
            }
        ]
    )

    choice = response.choices[0]

    raw = (
        choice.message.content or ""
    ).strip()

    if not raw:

        raise ValueError(
            "Model ne empty JSON response diya. "
            f"Finish reason: {choice.finish_reason}"
        )

    # Remove Markdown code fences if present
    raw = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        raw,
        flags=re.I
    ).strip()

    try:

        data = json.loads(raw)

    except json.JSONDecodeError:

        match = re.search(
            r"\{.*\}",
            raw,
            flags=re.S
        )

        if not match:

            raise ValueError(
                "Model ne valid JSON return nahi kiya: "
                + clean(raw, 250)
            )

        try:

            data = json.loads(match.group(0))

        except json.JSONDecodeError:

            raise ValueError(
                "JSON parsing failed: "
                + clean(raw, 250)
            )

    if not isinstance(data, dict):

        raise ValueError(
            "Model ka JSON response object nahi hai."
        )

    return data


# ==========================================
# 7. COMPACT SOURCES
# ==========================================

def compact(sources, limit=600):

    return [
        {
            "title": s["title"],
            "url": s["url"],
            "domain": s["domain"],
            "date": s["date"],
            "content": clean(s["content"], limit)
        }

        for s in sources
    ]


# ==========================================
# 8. IDENTIFY FACTUAL CLAIMS
# ==========================================

def identify_claims(question, sources):

    if not sources:
        return []

    data = ask_json(

        "Extract only explicit, checkable factual claims "
        "from supplied search results. "

        'Return JSON with this structure: '
        '{"claims":["claim 1","claim 2"]}. '

        "Maximum 3 claims. Do not add facts.",

        "QUESTION:\n"
        + clean(question, 450)

        + "\nRESULTS:\n"

        + json.dumps(
            compact(sources[:5], 500),
            ensure_ascii=False
        ),

        600
    )

    claims = data.get("claims", [])

    if not isinstance(claims, list):
        return []

    return list(
        dict.fromkeys(
            clean(x, 280)
            for x in claims
            if clean(x)
        )
    )[:3]


# ==========================================
# 9. VERIFY EACH CLAIM
# ==========================================

def verify_claim(claim):

    found = web_search(
        f'"{clean(claim, 220)}"',
        3
    )

    found += web_search(
        f'{clean(claim, 220)} official announcement',
        3
    )

    unique = []
    seen = set()

    for item in found:

        key = canonical_url(item["url"])

        if key not in seen:

            seen.add(key)

            unique.append(item)

    return unique[:4]


# ==========================================
# 10. EVIDENCE CLASSIFICATION
# ==========================================

def classify_evidence(evidence):

    if not evidence:

        return (
            "Not verified",
            "No relevant follow-up evidence was retrieved."
        )

    domains = {
        s["domain"]
        for s in evidence
        if s.get("domain")
    }

    possible_first_party = [
        s for s in evidence
        if "Possible first-party"
        in s.get("classification", "")
    ]

    if possible_first_party:

        return (
            "Possible first-party evidence",

            "The publisher may be the relevant organization; "
            "direct support must be checked in the page content."
        )

    if len(domains) >= 2:

        return (
            "Multiple-domain mentions; independence unconfirmed",

            "Different domains mention the claim, but copied "
            "or syndicated reporting has not been ruled out."
        )

    return (
        "Single-domain evidence",

        "Only one publisher domain was found in the retrieved evidence."
    )


# ==========================================
# 11. FORMAT SOURCES
# ==========================================

def render_source(source, extracted):

    body = (
        extracted.get(
            canonical_url(source["url"])
        )
        or source["content"]
    )

    return (
        f"- **{source['title']}** ({source['domain']})\n"

        f"  - Date: {source['date']}\n"

        f"  - Type: {source['classification']}\n"

        f"  - Evidence: {clean(body, 550)}\n"

        f"  - Link: {source['url']}"
    )


# ==========================================
# 12. MAIN RESEARCH FUNCTION
# ==========================================

def research_answer(question):

    print("Searching the web...")

    initial = web_search(
        question,
        6
    )

    if not initial:

        return (
            "Web search se usable sources nahi mile. "
            "Is liye current facts verify nahi kiye ja sakte."
        )

    print("Extracting selected pages...")

    extracted = extract_pages(
        [s["url"] for s in initial[:3]]
    )

    print("Identifying checkable claims...")

    claims = identify_claims(
        question,
        initial
    )

    if not claims:

        lines = [
            render_source(s, extracted)
            for s in initial[:4]
        ]

        return (
            "## Research result\n\n"

            "Koi specific checkable factual claim extract nahi hua, "
            "is liye kisi claim ko verified nahi keh raha.\n\n"

            "## Retrieved sources\n\n"

            + "\n\n".join(lines)
        )

    evidence_map = {}

    for i, claim in enumerate(claims, 1):

        print(
            f"Verifying claim {i}/{len(claims)}..."
        )

        evidence_map[claim] = verify_claim(claim)

    # Build verification report
    report = [
        "## Research and verification report"
    ]

    for claim, evidence in evidence_map.items():

        status, note = classify_evidence(evidence)

        report.append(
            f"### Claim: {claim}\n"
            f"**Assessment:** {status}\n"
            f"{note}"
        )

        if evidence:

            report.append(
                "**Retrieved evidence:**\n"
                + "\n".join(
                    render_source(s, extracted)
                    for s in evidence[:3]
                )
            )

        else:

            report.append(
                "No follow-up evidence retrieved."
            )

    report.append(
        "## Limitations\n"

        "- Search results are not proof of truth.\n"

        "- Different domains do not necessarily mean "
        "independent reporting.\n"

        "- A first-party domain is not automatically proof "
        "that its page directly supports a claim.\n"

        "- Missing publication dates are reported as unavailable, "
        "not guessed.\n"

        "- This is a limited web check, not an exhaustive fact-check."
    )

    # Generate a short overview
    try:

        print("Preparing concise verification report...")

        overview = llm.chat.completions.create(

            model=MODEL,

            temperature=0.2,

            max_completion_tokens=450,

            messages=[
                {
                    "role": "system",

                    "content": (
                        "Write a short overview in the same language "
                        "as the user's question. "

                        "Do not change evidence labels, add facts, "
                        "or claim independent verification. "

                        "Preserve URLs."
                    )
                },

                {
                    "role": "user",

                    "content": (
                        "Question: "
                        + clean(question, 300)

                        + "\nEvidence report:\n"

                        + "\n".join(report)[:6500]
                    )
                }
            ]
        )

        intro = (
            overview.choices[0].message.content or ""
        ).strip()

    except Exception as exc:

        print(
            "Overview generation note:",
            type(exc).__name__,
            clean(exc, 200)
        )

        intro = (
            "Retrieved evidence neeche di gayi hai. "
            "Status labels conservative rakhe gaye hain."
        )

    return (
        (intro + "\n\n" if intro else "")
        + "\n\n".join(report)
    )


# ==========================================
# 13. LANGGRAPH STATE
# ==========================================

class AgentState(TypedDict, total=False):

    question: str

    answer: str


# ==========================================
# 14. RESEARCH NODE
# ==========================================

def research_node(state: AgentState):

    question = clean(
        state.get("question", ""),
        1800
    )

    if not question:

        return {
            "answer": "Please apna question likhein."
        }

    try:

        answer = research_answer(question)

        return {
            "answer": answer
        }

    except Exception as exc:

        print(
            "Research error:",
            type(exc).__name__,
            clean(exc, 350)
        )

        return {
            "answer": (
                "Research process mein error aaya. "
                "Is request ko verified answer nahi kaha ja raha.\n\n"

                f"Technical detail: "
                f"{type(exc).__name__}: {clean(exc, 350)}"
            )
        }


# ==========================================
# 15. BUILD LANGGRAPH WORKFLOW
# ==========================================

workflow = StateGraph(AgentState)

workflow.add_node(
    "research",
    research_node
)

workflow.set_entry_point(
    "research"
)

workflow.add_edge(
    "research",
    END
)

agent = workflow.compile()


# ==========================================
# 16. PUBLIC FUNCTION FOR APP.PY
# ==========================================

def ask_agent(question: str) -> str:

    result = agent.invoke({
        "question": question
    })

    return str(
        result.get(
            "answer",
            "Research agent ne answer return nahi kiya."
        )
    )
