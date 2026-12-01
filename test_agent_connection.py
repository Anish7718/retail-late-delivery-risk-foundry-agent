"""
Smoke test for the saved Azure AI Foundry Agent.

Run from the project folder after:
    az login
    python test_agent_connection.py
"""

from azure.identity import AzureCliCredential
from azure.ai.projects import AIProjectClient

ENDPOINT = (
    "https://retail-foundry-2-resource.services.ai.azure.com/"
    "api/projects/retail-foundry-2"
)
AGENT_NAME = "retail-delivery-risk-agent"


def main():
    with AzureCliCredential() as credential:
        with AIProjectClient(
            endpoint=ENDPOINT,
            credential=credential,
            allow_preview=True,
        ) as project_client:
            openai_client = project_client.get_openai_client(
                agent_name=AGENT_NAME
            )
            conversation = openai_client.conversations.create()
            response = openai_client.responses.create(
                conversation=conversation.id,
                input=[
                    {
                        "role": "user",
                        "content": (
                            "Introduce yourself as a retail delivery risk "
                            "assistant. State that you provide decision "
                            "support and cannot guarantee delivery outcomes."
                        ),
                    }
                ],
            )

            answer = (getattr(response, "output_text", "") or "").strip()
            if not answer:
                raise RuntimeError("The agent returned an empty response.")

            print("\nFoundry Agent connection: SUCCESS")
            print(f"Agent: {AGENT_NAME}")
            print("\nAgent response:\n")
            print(answer)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nFoundry Agent connection: FAILED")
        print(f"{type(exc).__name__}: {exc}")
        raise
