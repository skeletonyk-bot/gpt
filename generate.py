"""
Text generation script — load a trained checkpoint and generate text.

Usage:
    python generate.py                          # interactive mode
    python generate.py --prompt "To be or"      # one-shot generation
    python generate.py --temperature 0.8 --top-k 50
"""

import argparse
import os

import torch

from config import ModelConfig
from data import TOKENIZER_FILE
from model import GPT
from tokenizer import BPETokenizer


def load_model(checkpoint_path: str, device: str) -> tuple[GPT, BPETokenizer]:
    """Load a trained model and its tokenizer from a checkpoint."""
    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model_config = checkpoint["model_config"]
    model = GPT(model_config)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()

    tokenizer = BPETokenizer()
    tokenizer.load(TOKENIZER_FILE)

    print(f"Loaded model from iter {checkpoint['iter']} (val loss: {checkpoint['best_val_loss']:.4f})")
    return model, tokenizer


def generate_text(
    model: GPT,
    tokenizer: BPETokenizer,
    prompt: str,
    max_tokens: int = 200,
    temperature: float = 1.0,
    top_k=None,
    device: str = "cpu",
) -> str:
    """Generate text from a prompt."""
    tokens = tokenizer.encode(prompt)
    idx = torch.tensor([tokens], dtype=torch.long, device=device)

    output = model.generate(idx, max_new_tokens=max_tokens, temperature=temperature, top_k=top_k)
    return tokenizer.decode(output[0].tolist())


def main():
    parser = argparse.ArgumentParser(description="Generate text with trained GPT")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--prompt", type=str, default=None, help="Text prompt (interactive if omitted)")
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        print(f"No checkpoint found at {args.checkpoint}")
        print("Run `python train.py` first to train a model.")
        return

    model, tokenizer = load_model(args.checkpoint, args.device)

    if args.prompt:
        # One-shot mode
        text = generate_text(
            model, tokenizer, args.prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            device=args.device,
        )
        print(f"\n{text}")
    else:
        # Interactive mode
        print("\nInteractive mode — type a prompt and press Enter (Ctrl+C to quit)\n")
        while True:
            try:
                prompt = input(">>> ")
                if not prompt.strip():
                    continue
                text = generate_text(
                    model, tokenizer, prompt,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    device=args.device,
                )
                print(f"\n{text}\n")
            except KeyboardInterrupt:
                print("\nBye!")
                break


if __name__ == "__main__":
    main()
