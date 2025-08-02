# app.py

import os
import PyPDF2
import numpy as np
import faiss
import gradio as gr
from datetime import datetime
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from typing import List
import warnings

warnings.filterwarnings("ignore")

class StudyMateSystem:
    def __init__(self, hf_api_key: str = None):  # ✅ Fixed constructor name
        if hf_api_key:
            os.environ["HUGGINGFACE_HUB_TOKEN"] = hf_api_key

        print("Loading models...")
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        self.qa_pipeline = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")
        self.text_generator = pipeline("text-generation", model="gpt2", max_length=150)
        self.summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

        self.documents = []
        self.document_embeddings = None
        self.faiss_index = None
        self.concept_library = {}
        self.study_sessions = []
        print("StudyMate initialized.")

    def extract_text_from_pdf(self, file_obj) -> str:
        reader = PyPDF2.PdfReader(file_obj)
        return "\n".join([page.extract_text() or "" for page in reader.pages])

    def chunk_text(self, text, chunk_size=500, overlap=50) -> List[str]:
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size - overlap):
            chunk = " ".join(words[i:i + chunk_size])
            if chunk.strip():
                chunks.append(chunk.strip())
        return chunks

    def process_pdfs(self, pdf_files) -> str:
        texts, info = [], []

        for pdf_file in pdf_files:
            text = self.extract_text_from_pdf(pdf_file)
            chunks = self.chunk_text(text)
            texts.extend(chunks)
            info += [{'filename': pdf_file.name, 'chunk_id': i, 'text': chunk} for i, chunk in enumerate(chunks)]

        if not texts:
            return "No valid text found in PDFs."

        embeddings = self.embedder.encode(texts, show_progress_bar=True)
        faiss.normalize_L2(embeddings)
        self.faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
        self.faiss_index.add(embeddings.astype('float32'))
        self.documents = info
        self.document_embeddings = embeddings

        return f"✅ Processed {len(pdf_files)} file(s) with {len(texts)} text chunks."

    def search_documents(self, query: str, top_k=3):
        if not self.faiss_index:
            return []
        query_vec = self.embedder.encode([query])
        faiss.normalize_L2(query_vec)
        scores, indices = self.faiss_index.search(query_vec.astype('float32'), top_k)

        return [
            {
                'text': self.documents[idx]['text'],
                'filename': self.documents[idx]['filename'],
                'chunk_id': self.documents[idx]['chunk_id'],
                'score': float(scores[0][i])
            }
            for i, idx in enumerate(indices[0]) if idx < len(self.documents)
        ]

    def answer_question(self, question: str) -> str:
        docs = self.search_documents(question, top_k=3)
        if not docs:
            return "No relevant content found."

        context = " ".join([doc['text'] for doc in docs])
        if len(context) > 1000:
            context = context[:1000]

        result = self.qa_pipeline(question=question, context=context)
        sources = ", ".join([f"{doc['filename']} (chunk {doc['chunk_id']})" for doc in docs])
        return f"📌 *Answer:* {result['answer']}\n\n🔍 *Confidence:* {result['score']:.2f}\n📚 *Sources:* {sources}"

    def explain_concept(self, concept: str) -> str:
        docs = self.search_documents(concept, top_k=2)
        if not docs:
            return f"'{concept}' not found in uploaded PDFs."

        context = docs[0]['text']
        prompt = f"Explain the concept: {concept}. Use the context: {context[:300]}"
        explanation = self.text_generator(prompt)[0]['generated_text']

        self.concept_library[concept] = {
            'explanation': explanation,
            'timestamp': datetime.now().isoformat()
        }

        return f"📘 *Concept:* {concept}\n\n{explanation}"

    def generate_viva_questions(self, topic: str, difficulty: str = "medium") -> str:
        templates = {
            "easy": [f"What is {topic}?", f"Define {topic}.", f"Give example of {topic}."],
            "medium": [f"Explain {topic}.", f"Compare {topic} with related topics."],
            "hard": [f"Critically evaluate {topic}.", f"What are future prospects of {topic}?"]
        }
        qs = templates.get(difficulty, templates["medium"])
        return f"🎤 *Viva Questions for {topic} ({difficulty.title()})*\n" + "\n".join([f"{i+1}. {q}" for i, q in enumerate(qs)])

    def summarize_pdfs(self, topic: str) -> str:
        docs = self.search_documents(topic, top_k=3)
        if not docs:
            return "No relevant content to summarize."

        context = " ".join([doc['text'] for doc in docs])
        summary = self.summarizer(context[:1024])[0]['summary_text']
        return f"📝 *Summary for '{topic}':*\n\n{summary}"


# Create interface
def create_interface():
    study_mate = StudyMateSystem()

    with gr.Blocks() as interface:
        gr.Markdown("# 📚 StudyMate - AI PDF Q&A & Study Assistant")

        with gr.Tab("Upload PDFs"):
            file_input = gr.File(file_types=[".pdf"], file_count="multiple")
            upload_btn = gr.Button("Process PDFs")
            upload_output = gr.Textbox(label="Output")

            upload_btn.click(study_mate.process_pdfs, inputs=[file_input], outputs=[upload_output])

        with gr.Tab("Ask Questions"):
            q_input = gr.Textbox(placeholder="Ask your study question")
            q_btn = gr.Button("Answer")
            q_output = gr.Textbox(label="Answer")
            q_btn.click(study_mate.answer_question, inputs=[q_input], outputs=[q_output])

        with gr.Tab("Explain Concept"):
            c_input = gr.Textbox(placeholder="Enter concept to explain")
            c_btn = gr.Button("Explain")
            c_output = gr.Textbox(label="Explanation")
            c_btn.click(study_mate.explain_concept, inputs=[c_input], outputs=[c_output])

        with gr.Tab("Viva Prep"):
            v_input = gr.Textbox(placeholder="Enter topic")
            v_level = gr.Dropdown(["easy", "medium", "hard"], value="medium", label="Difficulty")
            v_btn = gr.Button("Generate Questions")
            v_output = gr.Textbox(label="Viva Questions")
            v_btn.click(study_mate.generate_viva_questions, inputs=[v_input, v_level], outputs=[v_output])

        with gr.Tab("Summarize"):
            s_input = gr.Textbox(placeholder="Enter topic to summarize")
            s_btn = gr.Button("Summarize")
            s_output = gr.Textbox(label="Summary")
            s_btn.click(study_mate.summarize_pdfs, inputs=[s_input], outputs=[s_output])

    return interface


# Run the app only if this is the main script
if __name__ == "__main__":
    interface = create_interface()
    interface.launch()
