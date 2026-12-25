\# HR Policy AI Chatbot 🤖



An AI-powered HR Policy Assistant that uses \*\*Retrieval-Augmented Generation (RAG)\*\* to answer employee questions based on company HR policy documents.



\## 🚀 Overview



The HR Policy AI Chatbot helps employees quickly find information from HR policy handbooks using natural language queries.



Instead of manually searching through lengthy PDF documents, employees can ask questions and receive relevant answers with source citations.



\## ✨ Features



\- \*\*AI-powered question answering\*\* using Ollama and Llama 3.2.

\- \*\*Retrieval-Augmented Generation (RAG)\*\* for context-based responses.

\- \*\*PDF document upload\*\* for HR policy handbooks.

\- \*\*Semantic search\*\* using vector embeddings.

\- \*\*Hybrid retrieval and reranking\*\* for relevant document retrieval.

\- \*\*Source citations\*\* to identify supporting policy documents.

\- \*\*Document management\*\* with upload, list, refresh and delete functionality.

\- \*\*Multilingual responses\*\* supporting English, Hindi and Hinglish.

\- \*\*Fallback responses\*\* when information is unavailable in the policy documents.



\## 🛠️ Tech Stack



| Component | Technology |

|---|---|

| Backend | Python, FastAPI |

| Frontend | HTML, CSS, JavaScript |

| LLM | Ollama – Llama 3.2 |

| Vector Database | ChromaDB |

| Embeddings | Sentence Transformers |

| Reranking | Cross-Encoder |

| Retrieval | BM25 + Semantic Search |

| PDF Processing | PyPDF |

| API Documentation | Swagger UI |



\## 🏗️ Project Structure



```text

HR-Policy-Chatbot/

│

├── app/

│   ├── routes/

│   │   ├── chat.py

│   │   └── upload.py

│   │

│   ├── services/

│   │   ├── chunking.py

│   │   ├── llm.py

│   │   └── vector\_store.py

│   │

│   ├── chroma\_db/

│   └── uploads/

│

├── frontend/

│   └── index.html

│

├── main.py

├── reindex\_documents.py

├── requirements.txt

├── .gitignore

└── README.md

```



\## ⚙️ Installation \& Setup



\### 1. Clone the Repository



```bash

git clone https://github.com/avinandanyadavcse2025-max/HR-Policy-AI-Chatbot.git

cd HR-Policy-AI-Chatbot

```



\### 2. Create a Virtual Environment



```bash

python -m venv venv

```



Activate it on Windows PowerShell:



```powershell

.\\venv\\Scripts\\Activate.ps1

```



\### 3. Install Dependencies



```bash

pip install -r requirements.txt

```



\### 4. Install and Start Ollama



Download Ollama:



https://ollama.com/



Pull the required model:



```bash

ollama pull llama3.2:3b

```



Ensure Ollama is running before starting the chatbot.



\### 5. Start the Backend



```bash

uvicorn main:app --reload

```



Backend URL:



http://127.0.0.1:8000



Swagger API Documentation:



http://127.0.0.1:8000/docs



\### 6. Start the Frontend



Open another PowerShell terminal:



```powershell

python -m http.server 5500 --directory frontend

```



Open the application:



http://127.0.0.1:5500



\## 🔄 How It Works



1\. HR policy PDF documents are uploaded.

2\. Text is extracted and divided into smaller chunks.

3\. Embeddings are generated for document chunks.

4\. Chunks are stored in ChromaDB.

5\. Employee questions are processed through the retrieval pipeline.

6\. Relevant information is retrieved using semantic and keyword search.

7\. A reranker improves the relevance of retrieved results.

8\. Ollama generates an answer using the retrieved policy context.

9\. The chatbot returns an answer with source citations.



\## 🔐 Important Notes



\- Do not upload confidential HR documents or employee information to a public repository.

\- Uploaded policy documents and generated vector database files are excluded from Git.

\- Answers depend on the HR policy documents indexed in the system.

\- The chatbot should not invent policy information when the required information is unavailable.



\## 👨‍💻 Author



\*\*Avinandan Yadav\*\*



GitHub: https://github.com/avinandanyadavcse2025-max



\---



⭐ If you find this project interesting, consider giving the repository a star!

