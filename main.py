"""
Module 2:
Expose our Module 1 Banking Agent through AWS Bedrock AgentCore Runtime.

This file is the runtime adapter.

Core agent logic:
- banking_agent_module1.py

Runtime wrapper:
- main.py

In this module, we are not adding Gateway, Memory, or Policy yet.
We are only learning how to host our working agent on AgentCore Runtime.
"""

from typing import Any, Dict, Optional

try:
    from bedrock_agentcore import BedrockAgentCoreApp
except ImportError:
    from bedrock_agentcore.runtime import BedrockAgentCoreApp

from banking_agent_module import (
    banking_agent,
    banking_backend,
    extract_final_answer,
)


# ------------------------------------------------------------
# Create AgentCore Runtime App
# ------------------------------------------------------------

app = BedrockAgentCoreApp()


# ------------------------------------------------------------
# Helper: Extract user request from payload
# ------------------------------------------------------------

def extract_user_query(payload: Dict[str, Any]) -> str:
    """
    AgentCore invoke payload may come in different keys depending on client.

    We support:
    - prompt
    - user_query
    - message
    - input
    """

    user_query = (
        payload.get("prompt")
        or payload.get("user_query")
        or payload.get("message")
        or payload.get("input")
    )

    if not user_query:
        raise ValueError(
            "Missing user query. Please pass one of: prompt, user_query, message, input."
        )

    return str(user_query)


def extract_customer_id(payload: Dict[str, Any]) -> str:
    """
    For Module 2, we use a default test customer.

    Later, when we add Identity, this customer_id should come from
    authenticated user context instead of raw payload.
    """

    return str(payload.get("customer_id", "CUST1001"))


# ------------------------------------------------------------
# AgentCore Entrypoint
# ------------------------------------------------------------

@app.entrypoint
def invoke_banking_agent(
    payload: Dict[str, Any],
    context: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    This is the function AgentCore Runtime will invoke.

    Input payload example:
    {
        "prompt": "Why was I charged a credit card late fee?",
        "customer_id": "CUST1001"
    }

    Output:
    {
        "customer_id": "CUST1001",
        "answer": "...",
        "audit": [...]
    }
    """

    try:
        customer_id = extract_customer_id(payload)
        user_query = extract_user_query(payload)

        banking_backend.reset_audit_log()

        agent_input = f"""
        Customer ID: {customer_id}

        Customer Request:
        {user_query}
        """

        result = banking_agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": agent_input,
                    }
                ]
            },
            config={
                "recursion_limit": 15,
            },
        )

        final_answer = extract_final_answer(result)

        return {
            "status": "success",
            "customer_id": customer_id,
            "answer": final_answer,
            "audit": banking_backend.audit_log,
        }

    except Exception as error:
        return {
            "status": "error",
            "message": str(error),
        }


# ------------------------------------------------------------
# Start Local Runtime Server
# ------------------------------------------------------------

if __name__ == "__main__":
    app.run()