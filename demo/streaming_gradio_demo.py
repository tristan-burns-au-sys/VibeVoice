import os
import argparse
import torch
import gradio as gr
from vibevoice.modular.modeling_vibevoice_streaming_inference import VibeVoiceStreamingForConditionalGenerationInference
from vibevoice.processor.vibevoice_streaming_processor import VibeVoiceStreamingProcessor
from transformers.utils import logging

logging.set_verbosity_info()
logger = logging.get_logger(__name__)


def build_demo(model_path: str = "microsoft/VibeVoice-Realtime-0.5B", device: str = "cpu"):
    if device.lower() == "mpx":
        device = "mps"
    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"

    processor = VibeVoiceStreamingProcessor.from_pretrained(model_path)
    load_dtype = torch.float32 if device in {"mps", "cpu"} else torch.bfloat16
    attn_impl = "sdpa" if device != "cuda" else "flash_attention_2"

    model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
        model_path,
        torch_dtype=load_dtype,
        device_map="cpu" if device == "cpu" else None,
        attn_implementation=attn_impl,
    )
    if device == "mps":
        model.to("mps")
    model.eval()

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
        voice_path = os.path.join(voices_dir, speaker + ".pt")
        if not os.path.exists(voice_path):
            voice_path = os.path.join(voices_dir, speaker + ".pt")
        if not os.path.exists(voice_path):
            raise gr.Error(f"Voice preset not found: {speaker}")

        cached_prompt = torch.load(voice_path, map_location=device, weights_only=False)
        inputs = processor.process_input_with_cached_prompt(
            text=text,
            cached_prompt=cached_prompt,
            padding=True,
            return_tensors="pt",
            return_attention_mask=True,
        )
        for k, v in inputs.items():
            if torch.is_tensor(v):
                inputs[k] = v.to(device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=None,
            cfg_scale=1.5,
            tokenizer=processor.tokenizer,
            generation_config={"do_sample": False},
            verbose=False,
            all_prefilled_outputs=cached_prompt,
        )
        audio = outputs.speech_outputs[0]
        return (24000, audio.detach().cpu().numpy())

    with gr.Blocks(title="VibeVoice Streaming Demo") as demo:
        gr.Markdown("# VibeVoice Streaming Demo")
        with gr.Row():
            text = gr.Textbox(label="Text", lines=4)
            speaker = gr.Dropdown(choices=presets, value=presets[0], label="Speaker")
        btn = gr.Button("Generate")
        audio = gr.Audio(label="Generated Audio")
        btn.click(generate_audio, inputs=[text, speaker], outputs=audio)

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
