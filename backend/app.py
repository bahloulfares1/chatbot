from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from datasets import load_dataset
import torch
import os
import logging
from .retrieval_simple import SimpleRetriever

# ------------------ Configuration ------------------
MODEL_NAME = "distilgpt2"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Charger tokenizer et modèle
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(device)

# Définir un token de padding si nécessaire
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
model.resize_token_embeddings(len(tokenizer))

# Configure logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ------------------ Fine-tuning (optionnel) ------------------
# Le code d'entraînement est exécuté uniquement si on lance `python app.py`.
# Ceci évite de lancer l'entraînement automatiquement lors de l'import (par ex. uvicorn).
def run_fine_tuning():
    # Charger dataset
    dataset = load_dataset('text', data_files={'train':'dataset.txt'})

    def tokenize_function(examples):
        return tokenizer(examples['text'], truncation=True, padding='max_length', max_length=64)

    # Sur Windows : num_proc=1 pour éviter les erreurs multiprocessing
    tokenized_datasets = dataset.map(tokenize_function, batched=True, num_proc=1)

    training_args = TrainingArguments(
        output_dir="./results",
        overwrite_output_dir=True,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        save_steps=100,
        save_total_limit=1,
        logging_steps=10,
        learning_rate=5e-5,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets['train'],
    )

    logger.info("=== Début du fine-tuning ===")
    trainer.train()
    logger.info("=== Fine-tuning terminé ===")

    # Sauvegarde
    os.makedirs("./chatbot_finetuned", exist_ok=True)
    model.save_pretrained("./chatbot_finetuned")
    tokenizer.save_pretrained("./chatbot_finetuned")

# ------------------ FastAPI ------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Pour test local
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Charger modèle fine-tuné si disponible, sinon utiliser le modèle de base
if os.path.isdir("./chatbot_finetuned"):
    logger.info("Chargement du modèle fine-tuné depuis ./chatbot_finetuned")
    finetuned_model = AutoModelForCausalLM.from_pretrained("./chatbot_finetuned").to(device)
    finetuned_tokenizer = AutoTokenizer.from_pretrained("./chatbot_finetuned")
else:
    logger.warning("Aucun modèle fine-tuné trouvé dans ./chatbot_finetuned. Utilisation du modèle de base.")
    finetuned_model = model
    finetuned_tokenizer = tokenizer

# ------------------ Simple retrieval ------------------
# Charge le dataset et prépare un retriever léger (Q->A mapping + fuzzy)
try:
    retriever = SimpleRetriever(path='dataset.txt', cutoff=0.6)
    logger.info(f"Simple retriever chargé avec {len(retriever.pairs)} paires Q/A")
except Exception as e:
    logger.warning(f"Impossible de charger le retriever simple: {e}")
    retriever = None

class ChatRequest(BaseModel):
    message: str
    max_new_tokens: int = 50

@app.post("/chat")
async def chat(req: ChatRequest):
    prompt = req.message
    # 1) try simple retrieval first
    if retriever is not None:
        ans = retriever.retrieve(prompt)
        if ans:
            return {"reply": ans, "source": "retrieval"}
    # Tokenize and move tensors to device safely
    inputs = finetuned_tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    # generation: use pad_token_id and a deterministic default (greedy) to avoid odd samples
    gen_kwargs = dict(
        max_new_tokens=req.max_new_tokens,
        do_sample=False,
        pad_token_id=finetuned_tokenizer.eos_token_id,
    )
    outputs = finetuned_model.generate(**inputs, **gen_kwargs)
    text = finetuned_tokenizer.decode(outputs[0], skip_special_tokens=True)
    reply = text[len(prompt):].strip()
    if not reply:
        reply = text
    return {"reply": reply, "source": "generation"}
