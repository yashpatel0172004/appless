from langchain.chat_models import init_chat_model
from langchain.tools import tool
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
from difflib import get_close_matches
import json
import os
import re

load_dotenv()

model = init_chat_model(
    model="groq:qwen/qwen3-32b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0,
)

DATABASE_URL = os.getenv("DATABASE_URL")
engine = create_engine(DATABASE_URL)

user_context = {
    "user_id": 1,
    "name": "Yash Patel"
}

SELF_WORDS = {"i", "me", "my", "myself", "mine"}
pending_state = None

def normalize_user_reference(value, user_name):
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in SELF_WORDS:
        return user_name
    return value

def normalize_name_for_match(name: str):
    return re.sub(r"\s+", " ", name.strip().lower()) if name else ""

def title_case_name(name: str):
    if not name:
        return name
    return " ".join(word.capitalize() for word in name.strip().split())

def extract_json(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return match.group(0) if match else None

def find_contact_matches_local(participant_name: str, contacts: list):
    target = normalize_name_for_match(participant_name)
    if not target:
        return []

    exact_matches = []
    partial_matches = []

    for c in contacts:
        cname = normalize_name_for_match(c["name"])
        if cname == target:
            exact_matches.append(c)
        elif target in cname.split():
            partial_matches.append(c)

    if exact_matches:
        return exact_matches
    if partial_matches:
        return partial_matches

    all_names = [c["name"] for c in contacts]
    fuzzy = get_close_matches(participant_name, all_names, n=5, cutoff=0.75)
    return [c for c in contacts if c["name"] in fuzzy]

@tool
def get_contacts(user_id: int):
    """Fetch contacts for a given user_id from PostgreSQL"""
    query = text("""
        SELECT
            id,
            user_id,
            contact_name AS name,
            contact_phone AS phone,
            contact_user_id AS email
        FROM contacts
        WHERE user_id = :user_id
    """)
    with engine.connect() as conn:
        result = conn.execute(query, {"user_id": user_id})
        rows = result.fetchall()
    return [dict(row._mapping) for row in rows]

def get_my_contacts():
    return get_contacts.invoke({"user_id": user_context["user_id"]})

def extract_expense(user_input: str):
    system_prompt = f"""
You are a strict JSON generator.

The current logged-in user is:
- user_id: {user_context['user_id']}
- name: {user_context['name']}

Important normalization rule:
If the user refers to themselves as "I", "me", "my", "mine", or "myself",
convert that value to "{user_context['name']}" in the JSON output.

If user says "I paid Rahul 2000", include both the payer and the other person in participants.

Return ONLY valid JSON.

Output format EXACTLY:
{{
  "intent": "add_expense | get_balance | settle_payment | split_expense | unknown",
  "entities": {{
    "paid_by": "string or null",
    "amount": number or null,
    "participants": ["string"],
    "description": "string or null",
    "split": "equally | unequally | null",
    "group_expense": "yes | no",
    "unequally": null
  }},
  "confidence": number
}}
"""
    response = model.invoke(system_prompt + "\nUser: " + user_input)
    raw_text = response.content.strip()
    clean_json = extract_json(raw_text)

    if not clean_json:
        return {"error": "No JSON found", "raw": raw_text}

    try:
        result = json.loads(clean_json)
        entities = result.get("entities", {})

        entities["paid_by"] = normalize_user_reference(
            entities.get("paid_by"),
            user_context["name"]
        )

        participants = []
        for p in entities.get("participants", []):
            if isinstance(p, str) and p.strip():
                if p.strip().lower() in SELF_WORDS:
                    participants.append(title_case_name(user_context["name"]))
                else:
                    participants.append(title_case_name(p))

        paid_by = entities.get("paid_by")
        if paid_by and paid_by not in participants:
            participants.insert(0, title_case_name(paid_by))

        entities["participants"] = list(dict.fromkeys(participants))
        result["entities"] = entities
        return result
    except Exception:
        return {"error": "Invalid JSON", "raw": clean_json}

def validate_contacts(expense_data: dict):
    participants = expense_data.get("entities", {}).get("participants", [])
    contacts = get_my_contacts()

    results = []
    for p in participants:
        if normalize_name_for_match(p) == normalize_name_for_match(user_context["name"]):
            results.append({
                "participant": p,
                "status": "self",
                "candidates": [{
                    "name": user_context["name"],
                    "phone": None,
                    "email": None
                }]
            })
            continue

        matches = find_contact_matches_local(p, contacts)
        if matches:
            candidates = [
                {
                    "option": i + 1,
                    "id": m.get("id"),
                    "name": m.get("name"),
                    "phone": m.get("phone"),
                    "email": m.get("email"),
                }
                for i, m in enumerate(matches)
            ]
            candidates.append({
                "option": len(candidates) + 1,
                "id": None,
                "name": f"Add new contact: {p}",
                "phone": None,
                "email": None,
                "is_add_new": True
            })

            results.append({
                "participant": p,
                "status": "needs_confirmation",
                "candidates": candidates
            })
        else:
            results.append({
                "participant": p,
                "status": "not_found",
                "candidates": [
                    {
                        "option": 1,
                        "id": None,
                        "name": f"Add new contact: {p}",
                        "phone": None,
                        "email": None,
                        "is_add_new": True
                    }
                ]
            })

    return {
        "participants_validation": results,
        "needs_confirmation": any(r["status"] in ["needs_confirmation", "not_found"] for r in results),
    }

def save_contact(name: str, phone: str, email: str = None):
    query = text("""
        INSERT INTO contacts (user_id, contact_name, contact_phone, contact_user_id)
        VALUES (:user_id, :name, :phone, :email)
        RETURNING id, user_id, contact_name AS name, contact_phone AS phone, contact_user_id AS email
    """)
    with engine.begin() as conn:
        result = conn.execute(query, {
            "user_id": user_context["user_id"],
            "name": name,
            "phone": phone,
            "email": email
        })
        row = result.fetchone()
    return dict(row._mapping)

def save_expense(expense_data: dict):
    return {
        "status": "saved",
        "expense": expense_data
    }

def print_validation(validation):
    for item in validation.get("participants_validation", []):
        participant = item["participant"]
        status = item["status"]

        if status == "self":
            continue

        print(f"{participant} → choose one option:")
        for c in item["candidates"]:
            if c.get("is_add_new"):
                print(f"  {c['option']}) Add new contact for {participant}")
            else:
                print(f"  {c['option']}) {c['name']} | {c.get('phone') or 'no phone'} | {c.get('email') or 'no email'}")
        print("Reply with the option number.")

def resolve_choice(expense_data, validation_data, user_choice):
    updated_participants = []
    add_new_request = None

    for item in validation_data["participants_validation"]:
        participant = item["participant"]
        status = item["status"]

        if status == "self":
            updated_participants.append(participant)
            continue

        candidates = item.get("candidates", [])
        selected = next((c for c in candidates if str(c["option"]) == str(user_choice)), None)

        if not selected:
            return None, {"type": "invalid_option"}

        if selected.get("is_add_new"):
            add_new_request = {
                "participant": participant
            }
            updated_participants.append(participant)
        else:
            updated_participants.append(selected["name"])

    expense_data["entities"]["participants"] = updated_participants
    return expense_data, add_new_request

def main():
    global pending_state

    print("Expense assistant started. Type 'exit' to quit.")

    while True:
        user_input = input("\nEnter: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break

        if pending_state:
            state_type = pending_state["type"]

            if state_type == "choose_contact":
                if not user_input.isdigit():
                    print("Please reply with a valid option number.")
                    continue

                expense_data, resolution = resolve_choice(
                    pending_state["expense_data"],
                    pending_state["validation"],
                    user_input
                )

                if expense_data is None:
                    print("Invalid option. Please reply with a valid number.")
                    continue

                if resolution and resolution.get("participant"):
                    pending_state = {
                        "type": "add_new_contact",
                        "expense_data": expense_data,
                        "participant": resolution["participant"]
                    }
                    print(f"Please enter phone number for {resolution['participant']}:")
                    continue

                saved = save_expense(expense_data)
                print("Expense saved successfully.")
                print(json.dumps(saved, indent=2))
                pending_state = None
                continue

            elif state_type == "add_new_contact":
                phone = user_input.strip()
                if not phone:
                    print("Please enter a valid phone number.")
                    continue

                participant = pending_state["participant"]
                new_contact = save_contact(name=participant, phone=phone, email=None)

                updated_participants = [
                    new_contact["name"] if normalize_name_for_match(p) == normalize_name_for_match(participant) else p
                    for p in pending_state["expense_data"]["entities"]["participants"]
                ]
                pending_state["expense_data"]["entities"]["participants"] = updated_participants

                saved = save_expense(pending_state["expense_data"])
                print(f"New contact saved: {new_contact['name']} | {new_contact['phone']}")
                print("Expense saved successfully.")
                print(json.dumps(saved, indent=2))
                pending_state = None
                continue

        expense_data = extract_expense(user_input)

        if expense_data.get("error"):
            print("Sorry, I could not understand that expense.")
            continue

        validation = validate_contacts(expense_data)

        if validation.get("needs_confirmation"):
            print_validation(validation)
            pending_state = {
                "type": "choose_contact",
                "expense_data": expense_data,
                "validation": validation
            }
            continue

        saved = save_expense(expense_data)
        print("Expense saved successfully.")
        print(json.dumps(saved, indent=2))

if __name__ == "__main__":
    main()