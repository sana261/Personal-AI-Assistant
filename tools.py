
import json
from datetime import datetime, timezone, timedelta
from ddgs import DDGS


# =====================================
# CALCULATOR TOOL
# =====================================

def calculator(number1, number2, operation):

    if operation == "add":
        return number1 + number2

    elif operation == "subtract":
        return number1 - number2

    elif operation == "multiply":
        return number1 * number2

    elif operation == "divide":

        if number2 == 0:
            return "Cannot divide by zero"

        return number1 / number2

    return "Invalid operation"


# =====================================
# DATE AND TIME TOOL
# =====================================

def get_current_datetime():

    pakistan_time = timezone(timedelta(hours=5))

    now = datetime.now(pakistan_time)

    return now.strftime(
        "%A, %d %B %Y, %I:%M:%S %p PKT"
    )


# =====================================
# WEB SEARCH TOOL
# =====================================

def web_search(query):

    try:

        with DDGS() as ddgs:

            results = list(
                ddgs.text(
                    query,
                    max_results=5
                )
            )

        if not results:
            return "No search results found."

        output = []

        for item in results:

            output.append({
                "title": item.get("title", ""),
                "body": item.get("body", ""),
                "url": item.get("href", "")
            })

        return json.dumps(
            output,
            ensure_ascii=False
        )

    except Exception as e:

        return f"Search error: {e}"
