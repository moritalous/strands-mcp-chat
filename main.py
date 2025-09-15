import asyncio
import json
import os
import time
from contextlib import ExitStack
from functools import partial

import boto3
import nest_asyncio
import streamlit as st
import yaml
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamablehttp_client
from strands import Agent
from strands.models import BedrockModel
from strands.tools.mcp import MCPAgentTool, MCPClient
from strands.types.content import Message

st.set_page_config(page_title="MCPチャット", layout="wide")

nest_asyncio.apply()

with open("config/models.json", mode="rt", encoding="utf-8") as f:
    models = json.load(f)

mcp_json = filter(lambda x: x.endswith("mcp.json"), os.listdir("config"))


def mcp_clients(mcp_config: str) -> list[MCPClient]:
    with open(f"config/{mcp_config}", mode="rt") as f:
        mcp_json = json.load(f)

    clients: list[MCPClient] = []
    for _, config in mcp_json.get("mcpServers").items():
        if config.get("disabled", False):
            continue

        if "url" in config:
            clients.append(
                MCPClient(
                    partial(
                        streamablehttp_client,
                        url=config.get("url"),
                    )
                )
            )
        else:
            clients.append(
                MCPClient(
                    partial(
                        stdio_client,
                        StdioServerParameters(
                            command=config.get("command"),
                            args=config.get("args", []),
                            env=config.get("env", {}),
                        ),
                    )
                )
            )

    return clients


def write_message(message: Message):
    with st.chat_message(message["role"]):
        for content in message["content"]:
            for k, v in content.items():
                if k == "text":
                    st.write(v)
                elif k == "toolUse":
                    with st.expander(f"{k} : {v.get('name', '')}", expanded=True):
                        st.write(v)
                else:
                    with st.expander(k):
                        st.write(v)


async def main():
    st.title("MCPチャット")

    if "session_id" not in st.session_state:
        st.session_state.session_id = int(time.time())

    with st.sidebar:
        model = st.selectbox("モデルを選択してください", models.keys())
        mcp_config = st.selectbox("mcp.json", mcp_json)

        with open(f"config/{mcp_config}", mode="rt") as f:
            mcp_servers = json.load(f)

        def server_disabled(name, disabled):
            mcp_servers["mcpServers"][name]["disabled"] = disabled

            with open(f"config/{mcp_config}", mode="wt") as f:
                json.dump(mcp_servers, f, indent=2, ensure_ascii=False)

        for name, config in mcp_servers["mcpServers"].items():
            disabled = config.get("disabled", False)
            st.checkbox(
                name, not disabled, on_change=server_disabled, args=(name, not disabled)
            )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        write_message(message)

    if prompt := st.chat_input():
        with st.chat_message("user"):
            st.write(prompt)

        with ExitStack() as stack:
            tools: list[list[MCPAgentTool]] = []
            for client in mcp_clients(mcp_config):
                stack.enter_context(client)
                tools.append(client.list_tools_sync())

            agent = Agent(
                model=BedrockModel(
                    model_id=models[model]["model_id"],
                    boto_session=boto3.Session(
                        profile_name="mcp-book",
                        region_name=models[model]["region_name"],
                    ),
                    max_tokens=models[model]["max_tokens"],
                ),
                system_prompt="日本語で回答してください。",
                messages=st.session_state.messages,
                tools=tools,
                callback_handler=None,
            )

            user_message: Message = {
                "role": "user",
                "content": [{"text": prompt}],
            }

            if models[model]["cache"]:
                user_message["content"].append({"cachePoint": {"type": "default"}})

            async for event in agent.stream_async([user_message]):
                if "message" in event:
                    write_message(event["message"])

            # cachePointを削除
            for message in st.session_state.messages:
                message["content"] = [
                    item for item in message["content"] if "cachePoint" not in item
                ]

            with open(
                f"chat_history/{st.session_state.session_id}.yaml",
                mode="wt",
                encoding="utf-8",
            ) as f:
                yaml.dump(
                    {
                        "model": models[model]["model_id"],
                        "mcp_config": mcp_config,
                        "messages": st.session_state.messages,
                    },
                    f,
                    encoding="utf8",
                    allow_unicode=True,
                )


asyncio.run(main())
