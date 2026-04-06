User input
   ↓
main() controller loop
   ↓
pending_state check
   ├─ if waiting for contact choice → resolve_choice()
   ├─ if waiting for new contact phone → save_contact() → save_expense()
   └─ otherwise continue
   ↓
extract_expense(user_input)
   ↓
LLM model.invoke(...)
   ↓
strict JSON parse + cleanup in Python
   ↓
validate_contacts(expense_data)
   ↓
get_my_contacts()
   ↓
database query for contacts
   ↓
Python matching logic
   ├─ exact match
   ├─ partial match
   └─ fuzzy match
   ↓
print options to user
   ↓
user selects option
   ↓
resolve_choice()
   ↓
either:
   ├─ save_expense()
   └─ or save_contact() then save_expense()

   As of now it is able to do this much, after this we need to work out whether to add another model specifically to calculate and select the api's for querying the database or do it using the existing model. 
   Right now - 1 orchestrator agent, 1 model as tool and other tools are just pure python. 
   No need to use separate agent/model for contact validation or entry. 

   <img width="955" height="802" alt="image" src="https://github.com/user-attachments/assets/d56785ef-2f8e-4635-a269-ade89ff7d7bc" />

