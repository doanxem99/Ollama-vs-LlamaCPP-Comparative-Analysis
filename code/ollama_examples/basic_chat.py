"""
Basic Ollama Chat Examples

This script demonstrates simple text generation and chat interactions using Ollama.
It covers:
1. Simple text generation with ollama.generate()
2. Chat interface with ollama.chat()
3. Basic error handling

Requirements:
- Ollama must be installed and running
- At least one model pulled (e.g., llama2, mistral)

Usage:
    python basic_chat.py
"""

import ollama
from typing import Dict, List


def simple_generation(model: str = "llama2", prompt: str = "Why is the sky blue?") -> None:
    """
    Demonstrates basic text generation using ollama.generate().

    Args:
        model: Name of the model to use
        prompt: Input prompt for generation
    """
    print(f"\n{'='*60}")
    print("EXAMPLE 1: Simple Text Generation")
    print(f"{'='*60}")
    print(f"Model: {model}")
    print(f"Prompt: {prompt}")
    print("-" * 60)

    try:
        response = ollama.generate(model=model, prompt=prompt)
        print(f"Response:\n{response['response']}")
        print(f"\nGeneration Statistics:")
        print(f"  - Total Duration: {response.get('total_duration', 0) / 1e9:.2f}s")
        print(f"  - Load Duration: {response.get('load_duration', 0) / 1e9:.2f}s")

    except ollama.ResponseError as e:
        print(f"Error: {e}")
        print("Make sure Ollama is running and the model is available.")


def basic_chat(model: str = "llama2") -> None:
    """
    Demonstrates chat interface using ollama.chat().
    This maintains conversation context across messages.

    Args:
        model: Name of the model to use
    """
    print(f"\n{'='*60}")
    print("EXAMPLE 2: Chat Interface")
    print(f"{'='*60}")
    print(f"Model: {model}")
    print("-" * 60)

    messages = [
        {"role": "user", "content": "What is machine learning?"},
    ]

    try:
        print(f"\nUser: {messages[0]['content']}")
        response = ollama.chat(model=model, messages=messages)
        assistant_msg = response['message']['content']
        print(f"Assistant: {assistant_msg}")

        # Continue conversation
        messages.append({"role": "assistant", "content": assistant_msg})
        messages.append({"role": "user", "content": "Can you give me a simple example?"})

        print(f"\nUser: {messages[-1]['content']}")
        response = ollama.chat(model=model, messages=messages)
        print(f"Assistant: {response['message']['content']}")

    except ollama.ResponseError as e:
        print(f"Error: {e}")


def multi_turn_conversation(model: str = "llama2") -> None:
    """
    Demonstrates a multi-turn conversation with context preservation.

    Args:
        model: Name of the model to use
    """
    print(f"\n{'='*60}")
    print("EXAMPLE 3: Multi-turn Conversation")
    print(f"{'='*60}")
    print(f"Model: {model}")
    print("-" * 60)

    conversation = [
        "Tell me about Python programming.",
        "What are its main advantages?",
        "Can you summarize our discussion in one sentence?"
    ]

    messages: List[Dict[str, str]] = []

    try:
        for user_input in conversation:
            messages.append({"role": "user", "content": user_input})
            print(f"\nUser: {user_input}")

            response = ollama.chat(model=model, messages=messages)
            assistant_msg = response['message']['content']
            messages.append({"role": "assistant", "content": assistant_msg})

            print(f"Assistant: {assistant_msg}")

    except ollama.ResponseError as e:
        print(f"Error: {e}")


def main():
    """
    Main function to run all examples.
    """
    print("\nOllama Basic Chat Examples")
    print("=" * 60)

    # Check if Ollama is available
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
        simple_generation(model=available_model, prompt="Explain what a neural network is in one sentence.")
        basic_chat(model=available_model)
        multi_turn_conversation(model=available_model)

        print(f"\n{'='*60}")
        print("All examples completed successfully!")
        print(f"{'='*60}\n")

    except Exception as e:
        print(f"\nError: {e}")
        print("Make sure Ollama is installed and running.")
        print("Start Ollama with: ollama serve")


if __name__ == "__main__":
    main()
