# LangChain RAG Project

A simple Retrieval-Augmented Generation (RAG) system that allows you to ask questions about your documents using AI.

## Prerequisites

Before you begin, make sure you have:

1. **Python 3.8 or higher** installed on your computer

2. **A Google Gemini API Key**
   - Visit [Google AI Studio](https://aistudio.google.com/apikey)
   - Sign in with your Google account
   - Click "Create API Key" to generate a new key
   - Copy the API key (you'll need it in Step 3)

## Installation Steps

### Step 1: Install Python Packages

Open your terminal/command prompt and navigate to this project folder, then run:

```bash
pip install langchain-community langchain-chroma langchain-huggingface langchain-google-genai langchain-core langchain-text-splitters python-dotenv google-genai
```

**Note:** If you encounter permission errors, you may need to use:
```bash
pip install --user <package-name>
```
### Step 2: Create a `.env` File

1. In the project folder, create a new file named `.env` (with the dot at the beginning)
2. Open the `.env` file in a text editor
3. Add the following line, replacing `YOUR_API_KEY_HERE` with your actual Gemini API key:

```
GEMINI_API_KEY=YOUR_API_KEY_HERE
```
**Example:**
```
GEMINI_API_KEY=AIzaSyD1234567890abcdefghijklmnopqrstuvwxyz
```

4. Save the file

**Important:** The `.env` file is already in `.gitignore`, so your API key won't be accidentally shared if you upload this project to GitHub.

### Step 3: Verify Your Setup (Optional)

You can test if your API key is working by running:

```bash
python config.py
```
If you see "✅ Gemini API is working!" then you're all set!

## How to Run the Project

### Step 1: Create the Database

First, you need to process your documents and create a searchable database. The project comes with sample documents in the `data/books/` folder.

Run:

```bash
python create_database.py
```

This will:
- Load all `.md` files from the `data/books/` folder
- Split them into smaller chunks
- Create a searchable vector database in the `chroma/` folder

**Note:** The first time you run this, it will download the embedding model (about 80MB). This may take a few minutes depending on your internet connection.

### Step 2: Ask Questions

Once the database is created, you can ask questions about your documents:

```bash
python query_data.py "What is Python?"
```

Replace the text in quotes with any question you want to ask about the documents.

## Project Structure

```
langchain-rag/
├── data/
│   └── books/          # Put your .md files here
├── chroma/             # Vector database (created automatically)
├── create_database.py  # Script to build the database
├── query_data.py       # Script to ask questions
├── config.py           # Test your API key
├── compare_embeddings.py  # Testing script
├── .env                # Your API key (create this file)
└── README.md           # This file
```

## Adding Your Own Documents

1. Place your `.md` (Markdown) files in the `data/books/` folder
2. Run `python create_database.py` again to rebuild the database
3. Ask questions about your new documents!
