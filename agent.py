#!/usr/bin/env python3
"""
Gmail-to-Calendar Sync Agent

Searches Gmail for emails from a specific sender, analyzes the content
using Claude AI, and creates/updates Google Calendar events accordingly.

Usage:
    python agent.py boss@company.com
    python agent.py boss@company.com --instructions "Focus on meetings only"
"""

import os
import json
import base64
import argparse
from datetime import datetime
from typing import Any
from email.utils import parsedate_to_datetime

import anthropic
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

# ── Google API scopes ──────────────────────────────────────────────────────────

SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/calendar",
]

TOKEN_FILE = "token.json"
CREDENTIALS_FILE = "credentials.json"


# ── Google authentication ──────────────────────────────────────────────────────

def get_google_services():
    """Authenticate and return Gmail + Calendar service clients."""
    creds = None
    if os.path.exists(TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not os.path.exists(CREDENTIALS_FILE):
                raise FileNotFoundError(
                    f"'{CREDENTIALS_FILE}' not found. "
                    "Download it from the Google Cloud Console → APIs & Services → Credentials."
                )
            flow = InstalledAppFlow.from_client_secrets_file(CREDENTIALS_FILE, SCOPES)
            creds = flow.run_local_server(port=0)
        with open(TOKEN_FILE, "w") as f:
            f.write(creds.to_json())

    gmail = build("gmail", "v1", credentials=creds)
    calendar = build("calendar", "v3", credentials=creds)
    return gmail, calendar


# ── Low-level helpers ──────────────────────────────────────────────────────────

def _decode_body(payload: dict) -> str:
    """Recursively extract plain-text body from a Gmail message payload."""
    mime = payload.get("mimeType", "")
    if mime == "text/plain":
        data = payload.get("body", {}).get("data", "")
        if data:
            return base64.urlsafe_b64decode(data + "==").decode("utf-8", errors="replace")
    if mime.startswith("multipart/"):
        for part in payload.get("parts", []):
            text = _decode_body(part)
            if text:
                return text
    return ""


# ── Tool implementations ───────────────────────────────────────────────────────

def search_gmail(gmail_service, sender: str, max_results: int = 20) -> list[dict]:
    """Return message IDs for emails from *sender*."""
    result = (
        gmail_service.users()
        .messages()
        .list(userId="me", q=f"from:{sender}", maxResults=max_results)
        .execute()
    )
    messages = result.get("messages", [])
    return [{"id": m["id"], "threadId": m["threadId"]} for m in messages]


def read_email(gmail_service, message_id: str) -> dict:
    """Read a single Gmail message and return structured data."""
    msg = (
        gmail_service.users()
        .messages()
        .get(userId="me", id=message_id, format="full")
        .execute()
    )
    headers = {h["name"]: h["value"] for h in msg["payload"].get("headers", [])}
    body = _decode_body(msg["payload"])

    date_str = headers.get("Date", "")
    try:
        date_iso = parsedate_to_datetime(date_str).isoformat()
    except Exception:
        date_iso = date_str

    return {
        "id": message_id,
        "subject": headers.get("Subject", "(no subject)"),
        "from": headers.get("From", ""),
        "to": headers.get("To", ""),
        "date": date_iso,
        "body": body[:4000],  # cap to avoid context overflow
    }


def list_calendar_events(
    calendar_service, time_min: str, time_max: str
) -> list[dict]:
    """List primary-calendar events between *time_min* and *time_max* (RFC3339)."""
    result = (
        calendar_service.events()
        .list(
            calendarId="primary",
            timeMin=time_min,
            timeMax=time_max,
            singleEvents=True,
            orderBy="startTime",
        )
        .execute()
    )
    return [
        {
            "id": e["id"],
            "summary": e.get("summary", ""),
            "start": e.get("start", {}),
            "end": e.get("end", {}),
            "description": e.get("description", ""),
        }
        for e in result.get("items", [])
    ]


def create_calendar_event(calendar_service, event: dict) -> dict:
    """Insert a new event into the primary calendar."""
    created = (
        calendar_service.events()
        .insert(calendarId="primary", body=event)
        .execute()
    )
    return {
        "id": created["id"],
        "summary": created.get("summary", ""),
        "start": created.get("start", {}),
        "end": created.get("end", {}),
        "htmlLink": created.get("htmlLink", ""),
    }


def update_calendar_event(
    calendar_service, event_id: str, event: dict
) -> dict:
    """Patch an existing calendar event with new field values."""
    updated = (
        calendar_service.events()
        .patch(calendarId="primary", eventId=event_id, body=event)
        .execute()
    )
    return {
        "id": updated["id"],
        "summary": updated.get("summary", ""),
        "start": updated.get("start", {}),
        "end": updated.get("end", {}),
        "htmlLink": updated.get("htmlLink", ""),
    }


# ── Tool definitions for Claude ────────────────────────────────────────────────

TOOLS: list[dict] = [
    {
        "name": "search_gmail",
        "description": (
            "Search Gmail for emails from a specific sender. "
            "Returns a list of message objects with 'id' fields "
            "that can be passed to read_email."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "sender": {
                    "type": "string",
                    "description": "Email address (or partial address) of the sender.",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of messages to return. Default: 20.",
                },
            },
            "required": ["sender"],
        },
    },
    {
        "name": "read_email",
        "description": (
            "Fetch the full content of a Gmail message. "
            "Returns subject, sender, date, and body text."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "message_id": {
                    "type": "string",
                    "description": "The Gmail message ID returned by search_gmail.",
                },
            },
            "required": ["message_id"],
        },
    },
    {
        "name": "list_calendar_events",
        "description": (
            "List Google Calendar events within a time window. "
            "Use this to check for existing events before creating new ones "
            "to avoid duplicates."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "time_min": {
                    "type": "string",
                    "description": "Range start (RFC3339, e.g. 2025-01-01T00:00:00Z).",
                },
                "time_max": {
                    "type": "string",
                    "description": "Range end (RFC3339, e.g. 2025-12-31T23:59:59Z).",
                },
            },
            "required": ["time_min", "time_max"],
        },
    },
    {
        "name": "create_calendar_event",
        "description": (
            "Create a new Google Calendar event. "
            "Use dateTime (RFC3339) for timed events or date (YYYY-MM-DD) for all-day events."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "summary": {"type": "string", "description": "Event title."},
                "description": {
                    "type": "string",
                    "description": "Event description (include email subject + sender).",
                },
                "location": {"type": "string", "description": "Physical or virtual location."},
                "start": {
                    "type": "object",
                    "description": (
                        "Start time: {\"dateTime\": \"RFC3339\"} for timed events "
                        "or {\"date\": \"YYYY-MM-DD\"} for all-day events."
                    ),
                },
                "end": {
                    "type": "object",
                    "description": (
                        "End time: same format as start. "
                        "If unknown, assume 1 hour after start."
                    ),
                },
                "attendees": {
                    "type": "array",
                    "description": "Optional list of attendees [{\"email\": \"...\"}].",
                    "items": {"type": "object"},
                },
            },
            "required": ["summary", "start", "end"],
        },
    },
    {
        "name": "update_calendar_event",
        "description": (
            "Update fields on an existing Google Calendar event. "
            "Only include the fields you want to change."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "event_id": {
                    "type": "string",
                    "description": "The calendar event ID to update.",
                },
                "summary": {"type": "string", "description": "New event title."},
                "description": {"type": "string", "description": "New description."},
                "location": {"type": "string", "description": "New location."},
                "start": {
                    "type": "object",
                    "description": "New start time (RFC3339 dateTime or date string).",
                },
                "end": {
                    "type": "object",
                    "description": "New end time (RFC3339 dateTime or date string).",
                },
            },
            "required": ["event_id"],
        },
    },
]


# ── Tool dispatcher ────────────────────────────────────────────────────────────

def execute_tool(
    tool_name: str,
    tool_input: dict,
    gmail_service: Any,
    calendar_service: Any,
) -> str:
    """Dispatch a Claude tool call and return the result as a JSON string."""
    try:
        if tool_name == "search_gmail":
            result = search_gmail(
                gmail_service,
                sender=tool_input["sender"],
                max_results=tool_input.get("max_results", 20),
            )

        elif tool_name == "read_email":
            result = read_email(gmail_service, message_id=tool_input["message_id"])

        elif tool_name == "list_calendar_events":
            result = list_calendar_events(
                calendar_service,
                time_min=tool_input["time_min"],
                time_max=tool_input["time_max"],
            )

        elif tool_name == "create_calendar_event":
            event_body = {
                k: tool_input[k]
                for k in ("summary", "description", "location", "start", "end", "attendees")
                if k in tool_input
            }
            result = create_calendar_event(calendar_service, event=event_body)

        elif tool_name == "update_calendar_event":
            event_id = tool_input.pop("event_id")
            result = update_calendar_event(
                calendar_service, event_id=event_id, event=tool_input
            )

        else:
            result = {"error": f"Unknown tool: {tool_name}"}

    except Exception as exc:
        result = {"error": str(exc)}

    return json.dumps(result, default=str)


# ── Agent ──────────────────────────────────────────────────────────────────────

def run_agent(sender_email: str, instructions: str = "") -> None:
    """
    Run the Gmail-to-Calendar sync agent.

    Args:
        sender_email:  Email address of the sender to search for.
        instructions:  Optional extra instructions passed to the agent.
    """
    print(f"\n[agent] Starting Gmail → Calendar sync")
    print(f"[agent] Watching emails from: {sender_email}\n")

    gmail_service, calendar_service = get_google_services()

    today = datetime.utcnow().strftime("%Y-%m-%d")

    system_prompt = f"""\
You are a smart assistant that syncs email content to Google Calendar.

Today's date is {today}.

Your workflow:
1. Call search_gmail with the sender's address to find their emails.
2. Call read_email for each message to extract its content.
3. Identify any scheduling information in each email: meetings, appointments,
   deadlines, events, or other calendar-worthy items.
4. For each identified item, call list_calendar_events over the relevant date
   range to check whether an event already exists (to avoid duplicates).
5. Call create_calendar_event for new events, or update_calendar_event to
   patch an existing one with new details.
6. After processing all emails, provide a concise summary of every action taken
   (events created, updated, or skipped).

Rules:
- Only create or update events that are clearly implied by the email content.
- Prefer updating an existing matching event over creating a duplicate.
- If an email contains no scheduling information, skip it.
- For events without an explicit end time, assume a 1-hour duration.
- Use UTC (Z) timezone unless the email clearly specifies another timezone.
- Include the original email subject and sender in the event description.
"""

    user_content = f"Process emails from: {sender_email}"
    if instructions:
        user_content += f"\n\nAdditional instructions: {instructions}"

    client = anthropic.Anthropic()
    messages: list[dict] = [{"role": "user", "content": user_content}]

    # ── Agentic loop ───────────────────────────────────────────────────────────
    while True:
        response = client.messages.create(
            model="claude-opus-4-6",
            max_tokens=16000,
            thinking={"type": "adaptive"},
            system=system_prompt,
            tools=TOOLS,
            messages=messages,
        )

        tool_use_blocks = [b for b in response.content if b.type == "tool_use"]

        # Append the full assistant turn (preserves thinking + tool_use blocks)
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            for block in response.content:
                if block.type == "text":
                    print("\n[agent] Summary:")
                    print(block.text)
            break

        if response.stop_reason != "tool_use" or not tool_use_blocks:
            break

        # Execute every tool call and collect results
        tool_results = []
        for block in tool_use_blocks:
            input_preview = json.dumps(block.input)
            if len(input_preview) > 120:
                input_preview = input_preview[:120] + "..."
            print(f"[tool]  {block.name}  {input_preview}")

            result_json = execute_tool(
                block.name, dict(block.input), gmail_service, calendar_service
            )

            result_preview = result_json[:200] + ("..." if len(result_json) > 200 else "")
            print(f"        → {result_preview}\n")

            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result_json,
                }
            )

        messages.append({"role": "user", "content": tool_results})

    print("\n[agent] Done.")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Gmail-to-Calendar Sync Agent — "
            "scans emails from a sender and adds matching events to Google Calendar."
        )
    )
    parser.add_argument(
        "sender",
        help="Email address of the sender to watch (e.g. boss@company.com).",
    )
    parser.add_argument(
        "--instructions",
        "-i",
        default="",
        metavar="TEXT",
        help='Extra instructions for the agent (e.g. "Focus on meeting invites only").',
    )
    args = parser.parse_args()
    run_agent(sender_email=args.sender, instructions=args.instructions)


if __name__ == "__main__":
    main()
