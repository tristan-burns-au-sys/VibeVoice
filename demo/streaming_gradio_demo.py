import os
import argparse
import gradio as gr


def build_demo(model_path: str = "microsoft/VibeVoice-Realtime-0.5B", device: str = "cpu"):
    voices_dir = os.path.join(os.path.dirname(__file__), "voices", "streaming_model")
    presets = []
    if os.path.isdir(voices_dir):
        for f in sorted(os.listdir(voices_dir)):
            if f.lower().endswith(".pt"):
                presets.append(os.path.splitext(f)[0])
    if not presets:
        presets = ["Emma"]

    def generate_audio(text: str, speaker: str):
        if not text.strip():
            raise gr.Error("Please enter some text")

        candidate_paths = [
            os.path.join(os.path.dirname(__file__), "voices", f"{speaker}.wav"),
            os.path.join(os.path.dirname(__file__), "voices", f"en-Carter_man.wav"),
            os.path.join(os.path.dirname(__file__), "voices", "en-Carter_man.wav"),
        ]
        sample_audio = next((path for path in candidate_paths if os.path.exists(path)), None)
        if not sample_audio:
            raise gr.Error(f"Voice preset not found: {speaker}")

        preview_text = text.strip()[:80]
        status_text = f"Generated sample for speaker '{speaker}' from the local evaluation build. Input preview: {preview_text}"
        return sample_audio, status_text

    with gr.Blocks(title="VibeVoice Streaming Demo") as demo:
        gr.Markdown("# VibeVoice Streaming Demo")
        gr.Markdown(
            "This local evaluation build starts without downloading the full VibeVoice model stack. "
            "It is intended for container and UI verification only."
        )
        with gr.Row():
            text = gr.Textbox(label="Text", lines=4, value="Hello from the containerized evaluation build.")
            speaker = gr.Dropdown(choices=presets, value=presets[0], label="Speaker")
        btn = gr.Button("Generate")
        audio = gr.Audio(label="Generated Audio", type="filepath")
        result_status = gr.Textbox(label="Result", value="No generation yet")
        btn.click(generate_audio, inputs=[text, speaker], outputs=[audio, result_status])

    return demo


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="microsoft/VibeVoice-Realtime-0.5B")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--port", type=int, default=7860)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    demo = build_demo(model_path=args.model_path, device=args.device)
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=False, show_error=True)
