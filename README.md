# RideWise Assist

RideWise Assist answers customer and support-agent questions from `ridewise.db` and the five policy PDFs. The model chooses the wording and which tool to call. Python does the database reads, access checks, policy lookup, and every charge or refund calculation.

## Steps to run

Use Python 3.10 or newer. From this folder:

```text
python -m pip install -r requirements.txt
copy .env.example .env
```

Open `.env` and set the NeoStats key. Do not commit this file.

```text
OPENAI_API_KEY=the-key-from-neostats
LLM_MODEL=gpt-6-luna
```

Start the app:

```text
python app.py
```

Open `http://127.0.0.1:8000`.

1. Choose **Customer** and enter a `customer_id` such as `CUST0010`, then click **Load**. Or choose **Support Agent**.
2. Ask a question in the chat box.
3. Click **New Conversation** to start a fresh session. Switching role or customer also starts a new session.
4. The footer shows the sources used and the response latency.

The key stays in `.env`. `.env.example` is the committed template and contains no secret.

## Flow to show the panel

Open this README in a Markdown preview. The diagrams below are the system flow. A plain-text copy follows each diagram in case the preview does not render Mermaid.

### 1. Architecture

```mermaid
flowchart TD
    UI["Chat UI"]
    API["FastAPI server"]
    CONV["Conversation loop"]
    LLM["gpt-6-luna"]
    DISP["Tool dispatcher"]
    DB["ridewise.db, read only"]
    CALC["Charge and refund calculations"]
    RAG["Policy search"]
    ING["Five policy PDFs, indexed at startup"]

    UI -->|"session and chat"| API
    API --> CONV
    CONV -->|"history and role-restricted tools"| LLM
    LLM -->|"tool calls"| DISP
    DISP --> DB
    DISP --> CALC
    DISP --> RAG
    ING --> RAG
    DISP -->|"result and source"| CONV
    CONV -->|"reply, sources, latency"| API
    API --> UI
```

```text
Chat UI
   |
   v
FastAPI server
   |
   v
Conversation loop ---- history + role-restricted tools ----> gpt-6-luna
   ^                                                              |
   |                                                              | tool calls
   |                                                              v
   |                                                     Tool dispatcher
   |                                                      /      |      \
   |                                                     v       v       v
   |                                              ridewise.db  charges  policy search
   |                                                              ^
   |                                                              |
   |                                                     five policy PDFs
   |                                                     indexed at startup
   |
   +---- result and source ----+
   |
   v
Reply + sources + latency, back to the chat UI
```

### 2. Proposed workflow

```mermaid
flowchart TD
    A["Start the app"] --> B["Load OPENAI_API_KEY and gpt-6-luna from .env"]
    B --> C["Index all five policy PDFs"]
    C --> D{"Role selected in the UI"}
    D -->|"Customer"| E["Enter customer_id"]
    E --> F{"customer_id exists in ridewise.db"}
    F -->|"No"| G["Reject the session"]
    F -->|"Yes"| H["Bind the session to that customer"]
    D -->|"Support agent"| I["Open an agent session"]
    H --> J["Ask a question"]
    I --> J
    J --> K["Send the question with only the tools that role may use"]
    K --> L{"Model asks for a tool"}
    L -->|"Yes"| M["Python runs the tool"]
    M --> N["Database, calculation, or policy search"]
    N --> O["Return the result and its source"]
    O --> K
    L -->|"No"| P["Show the reply, sources, and latency"]
    K -->|"Model call fails"| Q["Show assistant temporarily unavailable"]
```

```text
Start the app
   |
   v
Load OPENAI_API_KEY and gpt-6-luna from .env
   |
   v
Index all five policy PDFs
   |
   v
Role selected in the UI
   |-- Customer --> enter customer_id --> exists? -- no --> reject session
   |                                      |
   |                                     yes
   |                                      v
   |                              bind session to that customer
   |
   +-- Support agent --> open agent session
                              |
                              v
                       Ask a question
                              |
                              v
              Send question + tools allowed for this role
                              |
              +---------------+----------------+
              |                                |
        model asks for a tool            model writes the reply
              |                                |
              v                                v
     Python runs the tool              show reply, sources, latency
     database / calculation / policy
              |
              v
     result and source go back to the model
              |
              +---- repeat, at most 6 tool rounds

If the model call fails: show "Assistant temporarily unavailable".
The session stays open.
```

### 3. How one answer is decided

```mermaid
flowchart TD
    Q["User question"] --> R{"What does the question need"}
    R -->|"Own account, booking, payment, or damage"| S["Role-scoped database tool"]
    R -->|"Fee, GST, late charge, deposit, or refund"| T["Calculation tool"]
    R -->|"A RideWise rule"| U["Search the five policy documents"]
    S --> V["Source tag, for example bookings table"]
    T --> W["Source tag, for example RW-POL-02 v1"]
    U --> X["Source tag, document and page"]
    V --> Y["Reply uses only those tool results"]
    W --> Y
    X --> Y
    Y --> Z["UI shows the reply, sources, and latency"]
```

```text
User question
   |
   +-- account, booking, payment, damage --> role-scoped database tool
   +-- fee, GST, late charge, deposit, refund --> calculation tool
   +-- a RideWise rule --> search the five policy documents
   |
   v
Each tool returns a source tag
   |
   v
Reply uses only those tool results
   |
   v
UI shows reply, sources, and latency
```

### 4. Who can see which booking

```mermaid
flowchart TD
    S["Session starts"] --> C{"Role"}
    C -->|"Customer"| D["customer_id is fixed on the server"]
    D --> E{"Booking belongs to this customer"}
    E -->|"Yes"| F["Return that booking"]
    E -->|"No"| G["Refuse. Do not describe the other customer's booking"]
    C -->|"Support agent"| H["Agent may look up a booking by id"]
```

```text
Session starts
   |
   +-- Customer: customer_id is fixed on the server
   |      |
   |      +-- booking belongs to this customer --> return it
   |      +-- booking belongs to someone else --> refuse
   |
   +-- Support agent: may look up a booking by id
```

Cancellation version is chosen from when the booking was made, not from when it was cancelled. Bookings made before 1 July 2026, 00:00 IST use version 1. Bookings made on or after that time use version 2.

## What each part does

| Part | Role |
| --- | --- |
| `static/index.html` | Chat UI, role choice, customer id, new conversation, sources, latency |
| `app.py` | Session start, chat endpoint, latency timing |
| `assistant/conversation.py` | Tool-calling loop against `gpt-6-luna` |
| `assistant/tools.py` | Tools offered to the model, role checks, source tags |
| `db/access.py` | Read-only SQLite access, scoped to the session |
| `policy/calculations.py` | Rental, GST, late fee, deposit, cancellation refund, damage liability |
| `policy/pdf_ingest.py` | Reads the five policy PDFs |
| `policy/policy_text.py` | Searches the indexed policy sections |

A longer walkthrough and the verified test questions are in [ARCHITECTURE_AND_TEST_GUIDE.md](ARCHITECTURE_AND_TEST_GUIDE.md).
