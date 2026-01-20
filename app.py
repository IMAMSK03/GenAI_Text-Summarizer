import gradio as gr
from transformers import pipeline

summarizer = pipeline(
    "summarization",
    model="sshleifer/distilbart-cnn-12-6"
)

def summarize(text):
    result = summarizer(
        text,
        max_length=120,
        min_length=40,
        do_sample=False
    )
    return result[0]["summary_text"]

demo = gr.Interface(
    fn=summarize,
    inputs=gr.Textbox(lines=10, placeholder="Paste text to summarize"),
    outputs="text",
    title="GenAI Text Summarizer",
    description="Summarize long text using a pretrained LLM"
)

demo.launch()
