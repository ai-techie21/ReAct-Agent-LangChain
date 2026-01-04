from typing import List
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langchain.tools import tool, BaseTool
from shared.callbacks import AgentCallbackHandler

load_dotenv()


def get_tool_by_name(tool_list: List[BaseTool], toolname: str) -> BaseTool:
    for t in tool_list:
        if t.name == toolname:
            return t
    raise ValueError(f"Tool {tool_name} not found")


@tool
def get_text_length(text: str) -> int:
    """This will return the length of text by characters"""
    print(f"get_text_length enter with {text=}")
    text = text.strip("'\n").strip('"')  # removing all non-alphabetic characters
    return len(text)


if __name__ == "__main__":
    print("Hello LangChain with bind_tools --> function calling!")

    tools = [get_text_length]

    llm = ChatOpenAI(
        temperature=0,
        model="deepseek-chat",
        callbacks=[AgentCallbackHandler()]
    )
    llm_with_tools = llm.bind_tools(tools)

    # start conversation
    messages = [HumanMessage(content="What is the length of the word: DOG")]

    while True:
        ai_message = llm_with_tools.invoke(messages)
        # if the model decided to call tool then executes it and append the result in messages
        tool_calls = getattr(ai_message, "tool_calls", None) or []
        if len(tool_calls) > 0:
            messages.append(ai_message)
            for tool_call in tool_calls:
                tool_name = tool_call.get("name")
                tool_args = tool_call.get("args", {})
                tool_call_id = tool_call.get("id")

                tool_to_use = get_tool_by_name(tools, tool_name)
                observation = tool_to_use.invoke(tool_args)
                print(f"observation={observation}")

                messages.append(
                    ToolMessage(content=str(observation), tool_call_id=tool_call_id)
                )

            # continue loop to allow the model to use observation
            continue
        #no tool call -> final answer
        print(ai_message.content)
        break

