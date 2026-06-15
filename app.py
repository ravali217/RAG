from flask import Flask, render_template, request
import faiss
import numpy as np
import torch

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM

app = Flask(__name__)

# =====================================
# LOAD EMBEDDING MODEL
# =====================================

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# =====================================
# LOAD LLM
# =====================================

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

llm = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto"
)

# =====================================
# POLICY CHUNKS
# =====================================

chunks = [

    "Employees receive 12 casual leaves annually.",

    "Employees receive 15 sick leaves annually.",

    "Unused casual leaves cannot be carried forward.",

    "Employees may work from home twice per week.",

    "Manager approval is required for additional remote work.",

    "Travel expenses are reimbursed within 30 days.",

    "Original receipts must be submitted for reimbursement.",

    "All employees are covered under company medical insurance.",

    "Dependent coverage is available for spouse and children."

]

# =====================================
# GENERATE EMBEDDINGS
# =====================================

chunk_embeddings = embedding_model.encode(
    chunks,
    convert_to_numpy=True
).astype("float32")

# =====================================
# CREATE FAISS INDEX
# =====================================

dimension = chunk_embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(chunk_embeddings)

# =====================================
# RETRIEVAL FUNCTION
# =====================================

def retrieve_chunks(question, top_k=3):

    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True
    ).astype("float32")

    distances, indices = index.search(
        query_embedding,
        top_k
    )

    retrieved = []

    for idx in indices[0]:
        retrieved.append(chunks[idx])

    return retrieved

# =====================================
# PROMPT TEMPLATE
# =====================================

def build_prompt(question, context):

    prompt = f"""
You are an Employee Policy Assistant.

Answer ONLY from the context provided.

Context:
{context}

Question:
{question}

Answer:
"""

    return prompt

# =====================================
# GENERATE ANSWER
# =====================================

def generate_answer(question):

    retrieved_chunks = retrieve_chunks(
        question
    )

    context = "\n".join(
        retrieved_chunks
    )

    prompt = build_prompt(
        question,
        context
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True
    )

    inputs = {
        k: v.to(llm.device)
        for k, v in inputs.items()
    }

    outputs = llm.generate(
        **inputs,
        max_new_tokens=100,
        temperature=0.2,
        do_sample=True
    )

    response = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    if "Answer:" in response:
        answer = response.split("Answer:")[-1].strip()
    else:
        answer = response

    return context, answer

# =====================================
# HOME PAGE
# =====================================

@app.route("/", methods=["GET", "POST"])

def home():

    answer = ""
    context = ""
    question = ""

    if request.method == "POST":

        question = request.form["question"]

        context, answer = generate_answer(
            question
        )

    return render_template(
        "index.html",
        question=question,
        context=context,
        answer=answer
    )

# =====================================
# MAIN
# =====================================

if __name__ == "__main__":
    app.run(
        debug=True
    )
