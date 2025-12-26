"""
ReAct Agent – Clean & Understandable Version
Author: You
Purpose: Learn ReAct workflow without magic
"""

# =========================================================
# STEP 1️⃣ – Imports & Environment Setup
# =========================================================

import os
import re
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# =========================================================
# STEP 2️⃣ – Define SIMPLE TOOLS (Dummy Logic)
# =========================================================

def calculate_weight(pets: str) -> str:
    """
    Dummy tool: returns fixed response
    """
    print("🛠️  Tool calculate_weight() executed")
    return "The combined weight is 30 kg"


def greet(name: str) -> str:
    """
    Dummy greeting tool
    """
    print("🛠️  Tool greet() executed")
    return f"Hello {name}, nice to meet you!"


# =========================================================
# STEP 3️⃣ – Register Allowed Tools
# =========================================================

KNOWN_ACTIONS = {
    "calculate_weight": calculate_weight,
    "greet": greet
}

# =========================================================
# STEP 4️⃣ – System Prompt (ReAct Rules)
# =========================================================

SYSTEM_PROMPT = """
You are a ReAct agent.

IMPORTANT RULES:
- If a question can be answered using a tool, YOU MUST use the tool.
- Do NOT say Action: None.
- Always choose the most relevant tool.

Follow this EXACT format:

Thought: your reasoning
Action: tool_name: input
Observation: tool result
Final Answer: final answer

Available tools:
- calculate_weight(pets)
- greet(name)
"""


# =========================================================
# STEP 5️⃣ – Regex to Detect Action from LLM Output
# =========================================================

ACTION_PATTERN = re.compile(r"Action:\s*(\w+)\s*:\s*(.*)")

# =========================================================
# STEP 6️⃣ – Agent Class (Memory + LLM Caller)
# =========================================================

class Agent:
    def __init__(self, system_prompt: str = ""):
        """
        STEP 6.1 – Initialize agent memory
        """
        self.messages = []

        if system_prompt:
            self.messages.append({
                "role": "system",
                "content": system_prompt
            })

        print("✅ Agent initialized with system prompt")

    def send(self, user_message: str) -> str:
        """
        STEP 6.2 – Send user message to agent
        """
        print("\n📨 STEP 6.2 – User message received")
        print("USER:", user_message)

        # Store user message
        self.messages.append({
            "role": "user",
            "content": user_message
        })

        # Call LLM
        response = self.call_llm()

        # Store assistant response
        self.messages.append({
            "role": "assistant",
            "content": response
        })

        print("\n🤖 STEP 6.3 – LLM response received")
        print(response)

        return response

    def call_llm(self) -> str:
        """
        STEP 6.4 – Call OpenAI Chat API
        """
        print("\n🧠 STEP 6.4 – Calling LLM with full memory")

        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            messages=self.messages
        )

        return completion.choices[0].message.content

# =========================================================
# STEP 7️⃣ – Create Agent Instance
# =========================================================

agent = Agent(system_prompt=SYSTEM_PROMPT)

# =========================================================
# STEP 8️⃣ – ReAct Control Loop (Reason → Act → Observe)
# =========================================================

def run_react(question: str):
    """
    Controls the ReAct loop
    """
    print("\n🚀 STEP 8.1 – Starting ReAct Agent")

    # Send initial question
    response = agent.send(question)

    while True:
        print("\n🔍 STEP 8.2 – Checking for Action in response")

        match = ACTION_PATTERN.search(response)

        if not match:
            print("\n✅ STEP 8.3 – No Action found. Final answer reached.")
            break

        action_name, action_input = match.groups()

        print(f"\n⚙️  STEP 8.4 – Action detected: {action_name}")
        print(f"Action Input: {action_input}")

        # Validate tool
        if action_name not in KNOWN_ACTIONS:
            raise Exception(f"❌ Unknown tool requested: {action_name}")

        # Execute tool
        observation = KNOWN_ACTIONS[action_name](action_input)

        # Send observation back to agent memory
        print("\n📩 STEP 8.5 – Sending Observation back to LLM")
        agent.messages.append({
            "role": "assistant",
            "content": f"Observation: {observation}"
        })

        # Call LLM again
        response = agent.call_llm()
        agent.messages.append({
            "role": "assistant",
            "content": response
        })

        print("\n🤖 LLM Response After Observation:")
        print(response)

# =========================================================
# STEP 9️⃣ – Program Entry Point
# =========================================================

if __name__ == "__main__":
    user_question = "I have two dogs. What is their combined weight?"
    run_react(user_question)
