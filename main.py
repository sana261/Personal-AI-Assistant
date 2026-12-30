
import os
import json

from dotenv import load_dotenv
from groq import Groq

from tools import calculator, get_current_datetime


# Load API Key
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

client = Groq(api_key=api_key)

MODEL = "openai/gpt-oss-120b"


# Conversation Memory
messages = [
    {
        "role": "system",
        "content": (
            "You are a helpful Personal AI Assistant. "
            "Use calculator for mathematical calculations. "
            "Whenever the user asks for current date or time, "
            "always call get_current_datetime. "
            "Never guess current date or time. "
            "The datetime tool returns Pakistan local time."
        )
    }
]


# Available Tools
tools = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Perform mathematical calculations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "number1": {"type": "number"},
                    "number2": {"type": "number"},
                    "operation": {
                        "type": "string",
                        "enum": [
                            "add",
                            "subtract",
                            "multiply",
                            "divide"
                        ]
                    }
                },
                "required": [
                    "number1",
                    "number2",
                    "operation"
                ]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_datetime",
            "description": "Get current date and time in Pakistan.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    }
]


# Execute Tools
def execute_tool(function_name, arguments):

    if function_name == "calculator":

        return calculator(
            arguments["number1"],
            arguments["number2"],
            arguments["operation"]
        )

    elif function_name == "get_current_datetime":

        return get_current_datetime()

    return "Tool not found."


# Limit Conversation Memory
def trim_messages():

    global messages

    user_positions = [
        i for i, msg in enumerate(messages)
        if msg["role"] == "user"
    ]

    if len(user_positions) > 2:

        start_position = user_positions[-2]

        messages = (
            [messages[0]]
            + messages[start_position:]
        )


# Start Assistant
print("===== MY PERSONAL AI ASSISTANT =====")
print("Assistant is ready!")
print("Timezone: Pakistan (PKT)")
print("Type 'exit' to stop.\n")


while True:

    user_input = input("You: ").strip()

    if user_input.lower() == "exit":

        print("Assistant: Goodbye!")
        break

    if not user_input:
        continue

    trim_messages()

    messages.append({
        "role": "user",
        "content": user_input
    })

    try:

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=0.2
        )

        assistant_message = response.choices[0].message

        # Handle Tool Calls
        while assistant_message.tool_calls:

            print("\n[DEBUG] Tool call detected!")

            messages.append(
                assistant_message.model_dump(exclude_none=True)
            )

            for tool_call in assistant_message.tool_calls:

                function_name = tool_call.function.name

                arguments = json.loads(
                    tool_call.function.arguments
                )

                print("[DEBUG] Executing:", function_name)

                result = execute_tool(
                    function_name,
                    arguments
                )

                print("[DEBUG] Result:", result)

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": str(result)
                })

            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=0.2
            )

            assistant_message = response.choices[0].message

        # Final Answer
        answer = assistant_message.content or ""

        messages.append({
            "role": "assistant",
            "content": answer
        })

        print("\nAssistant:", answer, "\n")

    except Exception as e:

        print("\nError:", e, "\n")




