from typing import Union, List
from dotenv import load_dotenv
from langchain_classic.agents.format_scratchpad import format_log_to_str
from langchain_classic.agents.output_parsers import ReActSingleInputOutputParser
from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool, render_text_description, Tool
from langchain_openai import ChatOpenAI

from shared.callbacks import AgentCallbackHandler

load_dotenv()


def get_tool_by_name(tool_list: List[Tool], toolname: str) -> Tool:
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
    print("Hello ReAct LangChain !")

    tools = [get_text_length]
    # this template follows the CoT (chain of thoughts) and Few-shot prompts (because we also given how we want the o/p)
    template = """
    Answer the following questions as best you can. You have access to the following tools:

    {tools}

    Use the following format:

    Question: the input question you must answer
    Thought: you should always think about what to do
    Action: the action to take, should be one of [{tool_names}]
    Action Input: the input to the action
    Observation: the result of the action
    ... (this Thought/Action/Action Input/Observation can repeat N times)
    Thought: I now know the final answer
    Final Answer: the final answer to the original input question

    Begin!

    Question: {input}
    Thought: {agent_scratchpad}
    """

    prompt = PromptTemplate.from_template(template=template).partial(
        tools=render_text_description(tools),
        tool_names=", ".join([t.name for t in tools]),
    )

    llm = ChatOpenAI(
        temperature=0,
        model="deepseek-chat",
        stop_sequences=["\nObservation", "Observation"],
        callbacks=[AgentCallbackHandler()],
    )
    intermediate_steps = []

    agent = (
            {
                "input": lambda x: x["input"],
                "agent_scratchpad": lambda x: format_log_to_str(x["agent_scratchpad"]),
            }
            | prompt
            | llm
            | ReActSingleInputOutputParser()
    )

    """Langchain output parser parse the agent response after each step and returns the object of either
     AgentAction | AgentFinish"""
    agent_step = ""
    while not isinstance(agent_step, AgentFinish):
        agent_step: Union[AgentAction, AgentFinish] = agent.invoke(
            {
                "input": "What is the length of the word: DOG",
                "agent_scratchpad": intermediate_steps,
            }
        )
        print(agent_step)

        if isinstance(agent_step, AgentAction):
            tool_name = agent_step.tool
            tool_to_use = get_tool_by_name(tools, tool_name)
            tool_input = agent_step.tool_input

            observation = tool_to_use.func(str(tool_input))
            print(f"observation={observation}")
            intermediate_steps.append((agent_step, str(observation)))

    if isinstance(agent_step, AgentFinish):
        print(agent_step.return_values)
