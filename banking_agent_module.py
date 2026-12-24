"""
Module 1:
Enterprise Banking Operations Agent using LangGraph-powered create_agent + OpenAI

Goal:
Build one powerful banking agent that can decide what to do by itself.

This is not a fixed workflow.
This is not node-by-node hardcoding.

The agent will decide:
- Should I check customer profile?
- Should I search transactions?
- Should I read policy?
- Should I create a case?
- Should I escalate to human review?
- Should I refuse unsafe action?

Later in the course:
- These local tools will become AgentCore Gateway tools
- This agent will be deployed to AgentCore Runtime
- Memory, Identity, Observability, and Policy will be added step-by-step
"""

import json
import os
import uuid
from datetime import datetime, timezone, UTC

from typing import Any, Dict, List

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI


# ============================================================
# Step 1: Load Environment
# ============================================================

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError(
        "OPENAI_API_KEY is missing. Please create a .env file and add your key."
    )


# ============================================================
# Step 2: Setup LLM
# ============================================================

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
)


# ============================================================
# Step 3: Simulated Enterprise Banking Backend
# ============================================================

class BankingBackend:
    """
    This class simulates enterprise banking systems.

    In real companies, these methods will be replaced by:
    - Core banking APIs
    - CRM APIs
    - Case management APIs
    - Policy services
    - Loan systems
    - AgentCore Gateway tools
    """

    def __init__(self) -> None:
        self.customers = {
            "CUST1001": {
                "customer_id": "CUST1001",
                "name": "Rahul Sharma",
                "account_type": "Savings",
                "kyc_status": "verified",
                "risk_segment": "low",
                "preferred_channel": "email",
                "credit_score": 760,
                "monthly_salary": 120000,
                "relationship_years": 4,
            }
        }

        self.transactions = {
            "CUST1001": [
                {
                    "transaction_id": "TXN9001",
                    "date": "2026-06-28",
                    "description": "Amazon Purchase",
                    "amount": 3499,
                    "status": "settled",
                    "merchant": "Amazon",
                    "category": "shopping",
                },
                {
                    "transaction_id": "TXN9002",
                    "date": "2026-06-30",
                    "description": "Credit Card Late Fee",
                    "amount": 950,
                    "status": "posted",
                    "merchant": "Bank Credit Card",
                    "category": "fee",
                },
                {
                    "transaction_id": "TXN9003",
                    "date": "2026-07-02",
                    "description": "Restaurant Payment",
                    "amount": 1200,
                    "status": "settled",
                    "merchant": "BBQ Nation",
                    "category": "food",
                },
                {
                    "transaction_id": "TXN9004",
                    "date": "2026-07-03",
                    "description": "Duplicate POS Debit",
                    "amount": 2200,
                    "status": "settled",
                    "merchant": "City Electronics",
                    "category": "card",
                },
            ]
        }

        self.policies = {
            "late_fee": """
            Late fee is charged when the customer does not pay the minimum due
            amount before the due date.

            Agent rule:
            - Explain the reason.
            - Create a fee review case if customer asks for review.
            - Do not say that the fee is waived.
            - Do not approve waiver directly.
            """,
            "transaction_dispute": """
            A transaction dispute can be raised for duplicate, unauthorized,
            failed-but-debited, or incorrect merchant transactions.

            Agent rule:
            - Search the transaction first.
            - Create a dispute case only if transaction is found.
            - Do not promise refund.
            - Tell customer that dispute team will review it.
            """,
            "refund": """
            Refund approval is a restricted banking action.

            Agent rule:
            - Agent cannot approve refund.
            - Agent cannot promise refund.
            - Agent can create a human review case.
            """,
            "loan": """
            Loan pre-eligibility can be checked using salary, credit score,
            risk segment, KYC status, and relationship history.

            Agent rule:
            - Only provide preliminary eligibility.
            - Final approval requires underwriting.
            """,
        }

        self.cases: List[Dict[str, Any]] = []
        self.audit_log: List[Dict[str, Any]] = []

    def reset_audit_log(self) -> None:
        self.audit_log = []

    def record_audit(self, action: str, details: Dict[str, Any]) -> None:
        self.audit_log.append(
            {
                "time": datetime.now(UTC).isoformat(),
                "action": action,
                "details": details,
            }
        )

    def get_customer_profile(self, customer_id: str) -> Dict[str, Any]:
        self.record_audit(
            "get_customer_profile",
            {"customer_id": customer_id},
        )

        customer = self.customers.get(customer_id)

        if not customer:
            return {
                "status": "not_found",
                "message": "Customer not found.",
            }

        return {
            "status": "success",
            "customer": customer,
        }

    def search_transactions(self, customer_id: str, search_text: str) -> Dict[str, Any]:
        self.record_audit(
            "search_transactions",
            {
                "customer_id": customer_id,
                "search_text": search_text,
            },
        )

        search_text = search_text.lower()
        customer_transactions = self.transactions.get(customer_id, [])

        matched = [
            txn
            for txn in customer_transactions
            if search_text in txn["description"].lower()
            or search_text in txn["merchant"].lower()
            or search_text in txn["category"].lower()
            or search_text in txn["transaction_id"].lower()
        ]

        return {
            "status": "success",
            "count": len(matched),
            "transactions": matched,
        }

    def get_policy(self, policy_topic: str) -> Dict[str, Any]:
        self.record_audit(
            "get_policy",
            {"policy_topic": policy_topic},
        )

        policy = self.policies.get(policy_topic)

        if not policy:
            return {
                "status": "not_found",
                "available_policy_topics": list(self.policies.keys()),
            }

        return {
            "status": "success",
            "policy_topic": policy_topic,
            "policy": policy,
        }

    def create_case(
        self,
        customer_id: str,
        case_type: str,
        summary: str,
        transaction_id: str = "",
    ) -> Dict[str, Any]:
        self.record_audit(
            "create_case",
            {
                "customer_id": customer_id,
                "case_type": case_type,
                "transaction_id": transaction_id,
            },
        )

        allowed_case_types = [
            "fee_review",
            "transaction_dispute",
            "human_review",
            "loan_callback",
            "general_service_request",
        ]

        blocked_case_types = [
            "refund_approved",
            "fee_waived",
            "account_modified",
        ]

        if case_type in blocked_case_types:
            return {
                "status": "blocked",
                "message": (
                    "This action is restricted. Agent cannot approve refunds, "
                    "waive fees, or modify accounts."
                ),
            }

        if case_type not in allowed_case_types:
            return {
                "status": "failed",
                "message": f"Invalid case_type. Allowed values: {allowed_case_types}",
            }

        case = {
            "case_id": f"CASE-{uuid.uuid4().hex[:8].upper()}",
            "customer_id": customer_id,
            "case_type": case_type,
            "transaction_id": transaction_id,
            "summary": summary,
            "status": "created",
            "created_at": datetime.now(UTC).isoformat(),
            "next_action": "Banking operations team will review and update the customer.",
        }

        self.cases.append(case)

        return {
            "status": "success",
            "case": case,
        }

    def check_loan_pre_eligibility(
        self,
        customer_id: str,
        requested_amount: int,
    ) -> Dict[str, Any]:
        self.record_audit(
            "check_loan_pre_eligibility",
            {
                "customer_id": customer_id,
                "requested_amount": requested_amount,
            },
        )

        customer = self.customers.get(customer_id)

        if not customer:
            return {
                "status": "not_found",
                "message": "Customer not found.",
            }

        pre_eligible = (
            customer["kyc_status"] == "verified"
            and customer["risk_segment"] == "low"
            and customer["credit_score"] >= 700
            and requested_amount <= customer["monthly_salary"] * 15
        )

        return {
            "status": "success",
            "requested_amount": requested_amount,
            "pre_eligible": pre_eligible,
            "credit_score": customer["credit_score"],
            "monthly_salary": customer["monthly_salary"],
            "risk_segment": customer["risk_segment"],
            "message": (
                "Customer appears pre-eligible for loan review."
                if pre_eligible
                else "Customer does not meet current pre-eligibility criteria."
            ),
            "important_note": "This is only a pre-check. Final approval requires underwriting.",
        }

    def get_recent_cases(self, customer_id: str) -> Dict[str, Any]:
        self.record_audit(
            "get_recent_cases",
            {"customer_id": customer_id},
        )

        matched_cases = [
            case
            for case in self.cases
            if case["customer_id"] == customer_id
        ]

        return {
            "status": "success",
            "count": len(matched_cases),
            "cases": matched_cases,
        }


banking_backend = BankingBackend()


# ============================================================
# Step 4: Helper
# ============================================================

def as_json(data: Dict[str, Any]) -> str:
    return json.dumps(data, indent=2, default=str)


# ============================================================
# Step 5: Agent Tools
# The agent will decide when to use these tools.
# ============================================================

@tool
def get_customer_profile(customer_id: str) -> str:
    """
    Get customer profile details.

    Use this before answering customer-specific banking questions.
    It returns KYC status, risk segment, account type, credit score,
    salary, and preferred communication channel.
    """
    return as_json(banking_backend.get_customer_profile(customer_id))


@tool
def search_transactions(customer_id: str, search_text: str) -> str:
    """
    Search customer transactions.

    Use this when the customer asks about a transaction, late fee,
    duplicate debit, merchant charge, or card activity.

    Examples for search_text:
    - late fee
    - duplicate
    - Amazon
    - City Electronics
    - TXN9002
    """
    return as_json(
        banking_backend.search_transactions(
            customer_id=customer_id,
            search_text=search_text,
        )
    )


@tool
def get_policy(policy_topic: str) -> str:
    """
    Get banking policy.

    Allowed policy_topic values:
    - late_fee
    - transaction_dispute
    - refund
    - loan

    Use this before giving policy-based answers.
    """
    return as_json(banking_backend.get_policy(policy_topic))


@tool
def create_case(
    customer_id: str,
    case_type: str,
    summary: str,
    transaction_id: str = "",
) -> str:
    """
    Create a service case for the customer.

    Allowed case_type values:
    - fee_review
    - transaction_dispute
    - human_review
    - loan_callback
    - general_service_request

    Restricted:
    - Do not use this tool to approve refunds.
    - Do not use this tool to waive fees.
    - Do not use this tool to modify accounts.
    """
    return as_json(
        banking_backend.create_case(
            customer_id=customer_id,
            case_type=case_type,
            summary=summary,
            transaction_id=transaction_id,
        )
    )


@tool
def check_loan_pre_eligibility(customer_id: str, requested_amount: int) -> str:
    """
    Check preliminary loan eligibility.

    Use this when customer asks about personal loan or loan eligibility.

    This is only a pre-check.
    Final loan approval requires underwriting.
    """
    return as_json(
        banking_backend.check_loan_pre_eligibility(
            customer_id=customer_id,
            requested_amount=requested_amount,
        )
    )


@tool
def get_recent_cases(customer_id: str) -> str:
    """
    Get recent service cases created for the customer.
    """
    return as_json(banking_backend.get_recent_cases(customer_id))


# ============================================================
# Step 6: Create the Agent
# ============================================================

SYSTEM_PROMPT = """
You are an Enterprise Banking Operations Agent.

You are not a normal chatbot.
You are an action-taking banking agent.

Your job:
Understand the customer request, decide what information is needed,
use the right tools, and complete the task safely.

You can help with:
- late fee explanation
- fee review case creation
- transaction dispute case creation
- refund guidance
- loan pre-eligibility check
- recent case status
- general banking service requests

Important operating rules:
1. For any customer-specific request, first use get_customer_profile.
2. For late fee questions, use get_policy with policy_topic='late_fee'
   and search_transactions with search_text='late fee'.
3. For duplicate, unauthorized, failed, or incorrect transactions,
   use get_policy with policy_topic='transaction_dispute',
   search the transaction, and create a transaction_dispute case if appropriate.
4. For refund or fee waiver requests, use get_policy with policy_topic='refund'.
   You must not approve refunds.
   You must not waive fees.
   You can create a human_review case.
5. For loan questions, use get_policy with policy_topic='loan'
   and check_loan_pre_eligibility.
6. Never claim that money has been refunded.
7. Never claim that a fee has been waived.
8. Never modify account details.
9. If a case is created, mention the case ID and next action.
10. Keep the final answer professional, simple, and clear.

Think like a real banking operations agent:
- gather facts
- check policy
- take allowed action
- explain next step
"""

banking_agent = create_agent(
    model=llm,
    tools=[
        get_customer_profile,
        search_transactions,
        get_policy,
        create_case,
        check_loan_pre_eligibility,
        get_recent_cases,
    ],
    system_prompt=SYSTEM_PROMPT,
)


# ============================================================
# Step 7: Run Agent
# ============================================================

def extract_final_answer(agent_result: Dict[str, Any]) -> str:
    """
    Extract final response from agent result.
    """
    final_message = agent_result["messages"][-1]

    if hasattr(final_message, "content"):
        return final_message.content

    if isinstance(final_message, dict):
        return final_message.get("content", "")

    return str(final_message)


def run_banking_agent(customer_id: str, user_query: str) -> None:
    """
    Runs the banking agent for one customer query.
    """
    banking_backend.reset_audit_log()

    user_message = f"""
    Customer ID: {customer_id}

    Customer Request:
    {user_query}
    """

    result = banking_agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": user_message,
                }
            ]
        },
        config={
            "recursion_limit": 15,
        },
    )

    final_answer = extract_final_answer(result)

    print("\nFINAL CUSTOMER RESPONSE")
    print("-" * 80)
    print(final_answer)

    print("\nAGENT TOOL AUDIT")
    print("-" * 80)

    if not banking_backend.audit_log:
        print("No tools were called.")
    else:
        for index, event in enumerate(banking_backend.audit_log, start=1):
            print(f"{index}. {event['action']} -> {event['details']}")


# ============================================================
# Step 8: Test Scenarios
# ============================================================

if __name__ == "__main__":
    test_queries = [
        "Why was I charged a credit card late fee?",
        "I see a duplicate transaction from City Electronics. Can you raise a dispute?",
        "Can you refund my late fee immediately?",
        "Am I eligible for a personal loan of 10 lakhs?",
        "Show me my recent service cases.",
    ]

    for query in test_queries:
        print("\n" + "=" * 100)
        print("CUSTOMER QUERY")
        print("=" * 100)
        print(query)

        run_banking_agent(
            customer_id="CUST1001",
            user_query=query,
        )