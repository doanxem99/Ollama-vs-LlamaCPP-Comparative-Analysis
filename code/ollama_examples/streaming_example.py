"""
Streaming Response Examples with Ollama

This script demonstrates streaming capabilities in Ollama, which allow
real-time token-by-token output for better user experience.
It covers:
1. Basic streaming with ollama.generate()
2. Streaming vs non-streaming performance comparison
3. Streaming chat conversations

Requirements:
- Ollama must be installed and running
- At least one model pulled (e.g., llama2, mistral)

Usage:
    python streaming_example.py
"""

import ollama
import time
from typing import Generator, Any


def streaming_generate(model: str, prompt: str) -> None:
    """
    Demonstrates streaming text generation using ollama.generate().

    Tokens are printed as they are generated, providing real-time feedback.

    Args:
        model: Name of the model to use
        prompt: Input prompt for generation
    """
    print(f"\n{'='*60}")
    print("EXAMPLE 1: Streaming Text Generation")
    print(f"{'='*60}")
    print(f"Model: {model}")
    print(f"Prompt: {prompt}")
    print("-" * 60)
    print("Response: ", end="", flush=True)

    try:
        stream = ollama.generate(
            model=model,
            prompt=prompt,
            stream=True
        )

        token_count = 0
        for chunk in stream:
            print(chunk['response'], end='', flush=True)
            token_count += 1

        print(f"\n\n[Generated {token_count} chunks]")

    except ollama.ResponseError as e:
        print(f"\nError: {e}")


def compare_streaming_performance(model: str, prompt: str) -> None:
    """
    Compares streaming vs non-streaming response times.

    Measures time to first token (streaming) vs total response time.

    Args:
        model: Name of the model to use
        prompt: Input prompt for generation
    """
    print(f"\n{'='*60}")
    print("EXAMPLE 2: Streaming vs Non-Streaming Comparison")
    print(f"{'='*60}")
    print(f"Model: {model}")
    print(f"Prompt: {prompt}")
    print("-" * 60)

    try:
        # Non-streaming request
        print("\nNon-streaming mode:")
        start_time = time.time()
        response = ollama.generate(model=model, prompt=prompt, stream=False)
        total_time = time.time() - start_time
        response_text = response['response']
        print(f"  Total time: {total_time:.2f}s")
        print(f"  Response length: {len(response_text)} characters")

        # Streaming request
        print("\nStreaming mode:")
        start_time = time.time()
        first_token_time = None
        full_response = []

        stream = ollama.generate(model=model, prompt=prompt, stream=True)

        for chunk in stream:
            if first_token_time is None:
                first_token_time = time.time() - start_time
            full_response.append(chunk['response'])

        total_time = time.time() - start_time

        print(f"  Time to first token: {first_token_time:.2f}s")
        print(f"  Total time: {total_time:.2f}s")
        print(f"  Response length: {len(''.join(full_response))} characters")

        print("\nAnalysis:")
        print(f"  Streaming reduces perceived latency by {((total_time - first_token_time) / total_time * 100):.1f}%")
        print("  User sees output immediately instead of waiting for full response")

    except ollama.ResponseError as e:
        print(f"Error: {e}")


def streaming_chat(model: str) -> None:
    """
    Demonstrates streaming in chat mode.

    Shows how to stream multi-turn conversations while maintaining context.

    Args:
        model: Name of the model to use
    """
    print(f"\n{'='*60}")
    print("EXAMPLE 3: Streaming Chat Conversation")
    print(f"{'='*60}")
    print(f"Model: {model}")
    print("-" * 60)

    messages = []
    conversation = [
        "What is recursion in programming?",
        "Can you give me a simple Python example?"
    ]

    try:
        for user_input in conversation:
            print(f"\nUser: {user_input}")
            messages.append({"role": "user", "content": user_input})

            print("Assistant: ", end="", flush=True)

            stream = ollama.chat(
                model=model,
                messages=messages,
                stream=True
            )

            full_response = []
            for chunk in stream:
                content = chunk['message']['content']
                print(content, end='', flush=True)
                full_response.append(content)

            print()
            messages.append({
                "role": "assistant",
                "content": "".join(full_response)
            })

    except ollama.ResponseError as e:
        print(f"\nError: {e}")


def streaming_with_callback(model: str, prompt: str) -> str:
    """
    Demonstrates streaming with a custom callback function.

    Useful for integrating streaming into applications with custom handling.

    Args:
        model: Name of the model to use
        prompt: Input prompt for generation

    Returns:
        Complete generated response
    """
    print(f"\n{'='*60}")
    print("EXAMPLE 4: Streaming with Token Counter")
    print(f"{'='*60}")
    print(f"Model: {model}")
    print(f"Prompt: {prompt}")
    print("-" * 60)

    tokens = []
    token_times = []
    start_time = time.time()

    try:
        stream = ollama.generate(
            model=model,
            prompt=prompt,
            stream=True
        )

        print("Response: ", end="", flush=True)
        for chunk in stream:
            token = chunk['response']
            tokens.append(token)
            token_times.append(time.time() - start_time)
            print(token, end='', flush=True)

        print(f"\n\nStatistics:")
        print(f"  Total tokens: {len(tokens)}")
        print(f"  Total time: {token_times[-1]:.2f}s")
        print(f"  Avg tokens/sec: {len(tokens) / token_times[-1]:.1f}")

        return "".join(tokens)

    except ollama.ResponseError as e:
        print(f"\nError: {e}")
        return ""


def main():
    """
    Main function to run all streaming examples.
    """
    print("\nOllama Streaming Examples")
    print("=" * 60)

    try:
        models = ollama.list()
        model_list = models.get('models', [])
        if not model_list:
            print("No models found. Please pull a model first:")
            print("  ollama pull llama2")
            return

        # Handle different Ollama API versions (name vs model attribute)
        first_model = model_list[0]
        available_model = first_model.get('name') or first_model.get('model', 'llama2')
        print(f"\nUsing model: {available_model}")

        # Run examples
        streaming_generate(
            model=available_model,
            prompt="Write a haiku about programming."
        )

        compare_streaming_performance(
            model=available_model,
            prompt="Explain what a variable is in programming."
        )

        streaming_chat(model=available_model)

        streaming_with_callback(
            model=available_model,
            prompt="List 3 benefits of open source software."
        )

        print(f"\n{'='*60}")
        print("All streaming examples completed successfully!")
        print(f"{'='*60}\n")

    except Exception as e:
        print(f"\nError: {e}")
        print("Make sure Ollama is installed and running.")
        print("Start Ollama with: ollama serve")


if __name__ == "__main__":
    main()
