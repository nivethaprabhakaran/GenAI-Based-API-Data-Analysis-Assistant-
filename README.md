# 📊 SmartAnalyst — GenAI API Data Analysis Assistant

> A production-ready AI-powered data assistant that understands natural language queries, fetches live data from APIs, generates pandas analysis code, and delivers intelligent insights — all in a beautiful dark-themed UI.

---

## 🚀 Live Demo

| Feature | Preview |
|---|---|
| AI Chat Agent | Ask anything in plain English |
| Auto tool selection | Agent decides which API to call |
| Pandas code generation | LLM writes & runs analysis code |
| Smart charts | Visualizations only when relevant |
| Conversation memory | Remembers context across turns |

---

## 🧠 How It Works

```
User Query
    │
    ▼
LangChain Agent (LLaMA3 via Groq)
    │
    ├──► FakeStore Tool  ──► requests.get(fakestoreapi.com)
    │         │                      │
    │         └── LLM writes ──► pandas code executes
    │
    └──► Weather Tool   ──► requests.get(wttr.in)
              │                      │
              └── LLM writes ──► python code executes
                        │
                        ▼
              LLM gives natural language answer
                        │
                        ▼
              Chart generated (only if relevant)
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **LLM** | LLaMA3-70B via Groq API |
| **Agent Framework** | LangChain (v1.3.1) |
| **UI** | Streamlit |
| **Data Processing** | Pandas |
| **Visualizations** | Plotly |
| **API Calls** | Requests |
| **Data Sources** | FakeStore API + wttr.in Weather |

---

## 📦 Project Structure

```
SmartAnalyst/
│
├── app.py              # Main application file
├── requirements.txt    # Python dependencies
├── README.md           # This file
└── venv/               # Virtual environment (not pushed to GitHub)
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/your-username/SmartAnalyst.git
cd SmartAnalyst
```

### 2. Create a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your Groq API key

Open `app.py` and replace the key at the top:
```python
GROQ_API_KEY = "your_groq_api_key_here"
```

> Get a free key at: https://console.groq.com

### 5. Run the app
```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`

---

## 📋 Requirements

Create a `requirements.txt` with:
```
streamlit
pandas
requests
plotly
langchain
langchain-groq
langchain-core
```

---

## 💬 Example Queries

### 🛒 Product Questions
- *"Which product has the highest rating?"*
- *"Show me all products under $20"*
- *"Compare average prices across categories"*
- *"What is the cheapest electronics product?"*
- *"Show top 5 most reviewed products"*

### 🌤️ Weather Questions
- *"What is the weather in Chennai today?"*
- *"Should I carry an umbrella in Mumbai?"*
- *"Is it too hot to go outside in Delhi?"*
- *"Compare weather between London and Tokyo"*
- *"What is the humidity in Singapore?"*

### 📊 Chart Queries
- *"Show me a chart of prices by category"*
- *"Visualize ratings distribution"*
- *"Compare weather across Chennai, Mumbai and Delhi"*

---

## 🔑 APIs Used

| API | Purpose |
|---|---|---|
| [FakeStore API](https://fakestoreapi.com) | Product & ecommerce data 
| [wttr.in](https://wttr.in) | Real-time weather data 
| [Groq](https://console.groq.com) | LLM inference (LLaMA3) 

---

## ✨ Features

- 🤖 **LangChain Agent** — automatically decides which tool to call based on your query
- 🐼 **Pandas Code Generation** — LLM writes and executes real analysis code on live data
- 💬 **Conversation Memory** — maintains context across multiple turns
- 📊 **Smart Charts** — Plotly charts appear only when the query needs visualization
- 🌙 **Dark UI** — clean, production-ready interface
- ⚡ **Fast** — Groq's LPU inference for near-instant responses

---

## 📸 Screenshots

> Chat Agent — natural language to insight
<img width="1888" height="861" alt="image" src="https://github.com/user-attachments/assets/3c7d798a-c53a-424d-9003-d8ed8d1d01a9" />
<img width="1843" height="822" alt="image" src="https://github.com/user-attachments/assets/1293f1f0-2f2d-4168-8880-4554f8a0478c" />


> Data Explorer — browse products and weather visually
<img width="1885" height="860" alt="image" src="https://github.com/user-attachments/assets/cee2cd79-3df6-4917-9861-322096038df4" />
<img width="1839" height="706" alt="image" src="https://github.com/user-attachments/assets/77d53b74-2f11-41e3-aa63-7f352fe81e72" />

<img width="1895" height="873" alt="image" src="https://github.com/user-attachments/assets/68500d27-588b-472e-80fe-7d4d1ab982d8" />

---

## 👩‍💻 Built With

- [Streamlit](https://streamlit.io)
- [LangChain](https://langchain.com)
- [Groq](https://groq.com)
- [Plotly](https://plotly.com)
- [FakeStore API](https://fakestoreapi.com)
- [wttr.in](https://wttr.in)


---

> Made with ❤️ as part of a GenAI Python Assignment
