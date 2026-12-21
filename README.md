# MyShelf AI – Personal Library Assistant

I have more books than I've read, and I often can't decide which one to pick next. MyShelf AI is a RAG chat assistant that knows my personal library. It recommends books that fit my mood or need, and answers only from what's on my shelf.

## How it works

Each book has a short Arabic card (title, author, genre, mood, summary). The cards are embedded and stored in ChromaDB. When I ask something, the closest cards are retrieved and sent to the LLM, which answers from them only, or says "I don't know". A window memory keeps recent messages, so follow-up questions work.

## Setup

```
conda create -n bookmatch python=3.11 -y
conda activate bookmatch
pip install -r requirements.txt
```
Copy `.env.example` to `.env` and add your Groq API key.

## Usage

```
python -m rag_app.main ingest
python -m rag_app.main chat
python -m rag_app.main reset
```

## Design decisions

- **Multilingual embeddings:** most of my books are Arabic, so I used `paraphrase-multilingual-MiniLM-L12-v2`.
- **One chunk per book:** each card is short and complete, so `CHUNK_SIZE=1500` keeps it whole and avoids the same book showing up twice.
- **LLM:** `openai/gpt-oss-120b` on Groq, fast and good with Arabic.

## Example

```
You: أبغى رواية حزينة
MyShelf: «اختراع العزلة» لبول أوستر، «صورة دوريان جراي» لأوسكار وايلد...

You: ايش رأيك برواية الخيميائي؟
MyShelf: لا أعرف، هذه المعلومة غير موجودة في مكتبتك.
```