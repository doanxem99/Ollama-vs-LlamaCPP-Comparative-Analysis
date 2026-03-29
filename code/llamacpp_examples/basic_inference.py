"""
Basic Inference with LlamaCPP

This script demonstrates fundamental text generation using llama-cpp-python,
the Python bindings for the llama.cpp library. It covers:
1. Model loading and configuration
2. Simple text completion
3. Chat-style generation with message formatting
4. Generation parameters and their effects

Requirements:
- llama-cpp-python installed (pip install llama-cpp-python)
- A GGUF model file downloaded locally

Usage:
    python basic_inference.py --model /path/to/model.gguf
"""

import argparse
import time
from typing import Optional
from llama_cpp import Llama


def load_model(
    model_path: str,
    n_ctx: int = 2048,
    n_gpu_layers: int = 0,
    verbose: bool = False
) -> Llama:
    """
    Load a GGUF model with specified configuration.

    Args:
        model_path: Path to the GGUF model file
        n_ctx: Context window size in tokens
        n_gpu_layers: Number of layers to offload to GPU (0 for CPU only)
        verbose: Whether to print loading progress

    Returns:
        Loaded Llama model instance
    """
    print(f"Loading model from: {model_path}")
    print(f"Context size: {n_ctx} tokens")
    print(f"GPU layers: {n_gpu_layers}")
    print("-" * 60)

    start_time = time.time()

    model = Llama(
        model_path=model_path,
        n_ctx=n_ctx,
        n_gpu_layers=n_gpu_layers,
        verbose=verbose
    )

    load_time = time.time() - start_time
    print(f"Model loaded in {load_time:.2f} seconds")
    print("-" * 60)

    return model


def simple_completion(
    model: Llama,
    prompt: str,
    max_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 40
) -> str:
    """
    Generate text completion for a given prompt.

    Args:
        model: Loaded Llama model
        prompt: Input text to complete
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature (higher = more random)
        top_p: Nucleus sampling probability
        top_k: Top-k sampling parameter

    Returns:
        Generated text completion
    """
    print(f"\n{'='*60}")
    print("EXAMPLE 1: Simple Text Completion")
    print(f"{'='*60}")
    print(f"Prompt: {prompt[:100]}...")
    print(f"Parameters: temp={temperature}, top_p={top_p}, top_k={top_k}")
    print("-" * 60)

    start_time = time.time()

    output = model(
        prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        echo=False
    )

    generation_time = time.time() - start_time
    response_text = output['choices'][0]['text']
    tokens_generated = output['usage']['completion_tokens']

    print(f"Response:\n{response_text}")
    print("-" * 60)
    print(f"Tokens generated: {tokens_generated}")
    print(f"Generation time: {generation_time:.2f}s")
    print(f"Speed: {tokens_generated / generation_time:.1f} tokens/sec")

    return response_text


def chat_completion(
    model: Llama,
    messages: list,
    max_tokens: int = 256,
    temperature: float = 0.7
) -> str:
    """
    Generate chat-style completion using message format.

    Args:
        model: Loaded Llama model
        messages: List of message dictionaries with 'role' and 'content'
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature

    Returns:
        Assistant's response text
    """
    print(f"\n{'='*60}")
    print("EXAMPLE 2: Chat Completion")
    print(f"{'='*60}")

    for msg in messages:
        print(f"{msg['role'].capitalize()}: {msg['content'][:80]}...")
    print("-" * 60)

    start_time = time.time()

    output = model.create_chat_completion(
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature
    )

    generation_time = time.time() - start_time
    response_text = output['choices'][0]['message']['content']

    print(f"Assistant: {response_text}")
    print("-" * 60)
    print(f"Generation time: {generation_time:.2f}s")

    return response_text


def compare_temperatures(model: Llama, prompt: str) -> None:
    """
    Demonstrate the effect of temperature on generation.

    Args:
        model: Loaded Llama model
        prompt: Input prompt for comparison
    """
    print(f"\n{'='*60}")
    print("EXAMPLE 3: Temperature Comparison")
    print(f"{'='*60}")
    print(f"Prompt: {prompt}")
    print("-" * 60)

    temperatures = [0.1, 0.5, 0.9]

    for temp in temperatures:
        print(f"\nTemperature = {temp}:")
        output = model(
            prompt,
            max_tokens=50,
            temperature=temp,
            top_p=0.9,
            echo=False
        )
        print(f"  {output['choices'][0]['text'].strip()}")


def generation_with_stop_tokens(
    model: Llama,
    prompt: str,
    stop: list
) -> str:
    """
    Generate text with custom stop tokens.

    Args:
        model: Loaded Llama model
        prompt: Input prompt
        stop: List of stop sequences

    Returns:
        Generated text
    """
    print(f"\n{'='*60}")
    print("EXAMPLE 4: Generation with Stop Tokens")
    print(f"{'='*60}")
    print(f"Prompt: {prompt}")
    print(f"Stop tokens: {stop}")
    print("-" * 60)

    output = model(
        prompt,
        max_tokens=256,
        temperature=0.7,
        stop=stop,
        echo=False
    )

    response_text = output['choices'][0]['text']
    finish_reason = output['choices'][0]['finish_reason']

    print(f"Response: {response_text}")
    print(f"Finish reason: {finish_reason}")

    return response_text


def main():
    """
    Main function demonstrating LlamaCPP basic inference.
    """
    parser = argparse.ArgumentParser(description='LlamaCPP Basic Inference Examples')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to GGUF model file')
    parser.add_argument('--n_ctx', type=int, default=2048,
                        help='Context window size')
    parser.add_argument('--n_gpu_layers', type=int, default=0,
                        help='Number of GPU layers (0 for CPU only)')

    args = parser.parse_args()

    print("\nLlamaCPP Basic Inference Examples")
    print("=" * 60)

    try:
        model = load_model(
            model_path=args.model,
            n_ctx=args.n_ctx,
            n_gpu_layers=args.n_gpu_layers
        )

        simple_completion(
            model,
            prompt="Explain what machine learning is in simple terms:",
            max_tokens=150,
            temperature=0.7
        )

        chat_completion(
            model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What is Python used for?"}
            ],
            max_tokens=150
        )

        compare_temperatures(
            model,
            prompt="The future of artificial intelligence is"
        )

        generation_with_stop_tokens(
            model,
            prompt="List three programming languages:\n1.",
            stop=["\n4.", "\n\n"]
        )

        print(f"\n{'='*60}")
        print("All examples completed successfully!")
        print(f"{'='*60}\n")

    except FileNotFoundError:
        print(f"Error: Model file not found at {args.model}")
        print("Please provide a valid path to a GGUF model file.")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
