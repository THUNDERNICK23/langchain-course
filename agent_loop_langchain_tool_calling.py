from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

load_dotenv()

MAX_ITERATIONS = 10
MODEL = "gpt-oss:20b"

# ----- Tools-----

@tool
def get_product_price(product: str) -> float:
    """Get the price of a product"""
    print(f">>> Executing tool get_product_price for {product}")
    prices = {
        "laptop": 1000.0,
        "gpu": 2000.0,
        "monitor": 300.0
    }
    return prices.get(product, 0.0)


@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price.
    Available discount tiers: gold, silver, bronze"""
    print(f">>> Executing tool apply_discount for {price} with discount tier {discount_tier}")
    discount_percentage = {
        "gold": 25,
        "silver": 10,
        "bronze": 5
    }

    discount_amount = round(price * (discount_percentage.get(discount_tier, 0.0) / 100), 2)
    return price - discount_amount

# ----- Agent -----

@traceable(name = "Agent Loop LangChain Tool Calling")
def run_agent(query: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {t.name: t for t in tools}

    llm = init_chat_model(f"ollama:{MODEL}", temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    print(f"Question:{query}")
    print("#" * 60)

    messages = [
        SystemMessage(
            content=(
                "You are a helpful shopping assistant. "
                "You have access to a product catalog tool "
                "and a discount tool.\n\n"
                "STRICT RULES — you must follow these exactly:\n"
                "1. NEVER guess or assume any product price. "
                "You MUST call get_product_price first to get the real price.\n"
                "2. Only call apply_discount AFTER you have received "
                "a price from get_product_price. Pass the exact price "
                "returned by get_product_price — do NOT pass a made-up number.\n"
                "3. NEVER calculate discounts yourself using math. "
                "Always use the apply_discount tool.\n"
                "4. If the user does not specify a discount tier, "
                "ask them which tier to use — do NOT assume one."
            )
        ),
        HumanMessage(content=query),
    ]

    for iteration in range(MAX_ITERATIONS):
        print(f"\n--- Iter {iteration}---")

        ai_message = llm_with_tools.invoke(messages)
        tool_calls = ai_message.tool_calls

        # If no tool calls, give this answer
        if not tool_calls:
            print(f"\n Final Answer: {ai_message.content}")
            return ai_message.content

        # Process first tool call
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")

        print(f"Tool selected {tool_name} with args: {tool_args}")

        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool {tool_name} not fount")

        observation = tool_to_use.invoke(tool_args)
        print(f"Tool observation {observation}")

        messages.append(ai_message)
        messages.append(
            ToolMessage(content=str(observation), tool_call_id=tool_call_id)
        )
    print("ERROR: Max iterations reached without an answer")
    return None

# ----- Main -----
if __name__ == "__main__":
    print(">>> Starting agent loop")
    result = run_agent("What is the price of a laptop with a gold discount?")