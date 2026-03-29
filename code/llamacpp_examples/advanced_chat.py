"""
Advanced Interactive Chat with LlamaCPP

This script demonstrates advanced chat capabilities using llama-cpp-python:
1. Interactive chat with persistent conversation history
2. Custom sampling parameters with real-time adjustment
3. System prompt configuration
4. Streaming response generation
5. Conversation statistics and memory management

Requirements:
- llama-cpp-python installed (pip install llama-cpp-python)
- A GGUF model file downloaded locally

Usage:
    python advanced_chat.py --model /path/to/model.gguf
    python advanced_chat.py --model /path/to/model.gguf --n_gpu_layers 35
"""

import argparse
import time
import sys
from typing import List, Dict, Optional, Iterator
from dataclasses import dataclass, field
from llama_cpp import Llama


@dataclass
class SamplingConfig:
    """Configuration for text generation sampling."""
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    repeat_penalty: float = 1.1
    max_tokens: int = 512

    def __str__(self) -> str:
        return (
            f"temp={self.temperature}, top_p={self.top_p}, "
            f"top_k={self.top_k}, repeat_penalty={self.repeat_penalty}"
        )


@dataclass
class ConversationStats:
    """Track conversation statistics."""
    total_turns: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_generation_time: float = 0.0
    session_start: float = field(default_factory=time.time)

    def add_turn(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        generation_time: float
    ) -> None:
        """Record statistics for a conversation turn."""
        self.total_turns += 1
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens
        self.total_generation_time += generation_time

    def summary(self) -> str:
        """Generate statistics summary."""
        session_duration = time.time() - self.session_start
        avg_speed = (
            self.total_completion_tokens / self.total_generation_time
            if self.total_generation_time > 0 else 0
        )
        return (
            f"\nConversation Statistics:\n"
            f"  Total turns: {self.total_turns}\n"
            f"  Prompt tokens: {self.total_prompt_tokens}\n"
            f"  Completion tokens: {self.total_completion_tokens}\n"
            f"  Total generation time: {self.total_generation_time:.2f}s\n"
            f"  Average speed: {avg_speed:.1f} tokens/sec\n"
            f"  Session duration: {session_duration:.1f}s"
        )


class LlamaChatbot:
    """
    Advanced chatbot with custom sampling and conversation management.

    Features:
    - Persistent conversation history
    - Configurable sampling parameters
    - Streaming response generation
    - Memory-efficient context management
    """

    def __init__(
        self,
        model_path: str,
        n_ctx: int = 4096,
        n_gpu_layers: int = 0,
        system_prompt: Optional[str] = None
    ):
        """
        Initialize the chatbot with model configuration.

        Args:
            model_path: Path to GGUF model file
            n_ctx: Context window size
            n_gpu_layers: Layers to offload to GPU
            system_prompt: Optional system prompt
        """
        print(f"Loading model: {model_path}")
        print(f"Context size: {n_ctx}, GPU layers: {n_gpu_layers}")

        self.model = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=False
        )

        self.n_ctx = n_ctx
        self.messages: List[Dict[str, str]] = []
        self.sampling = SamplingConfig()
        self.stats = ConversationStats()

        if system_prompt:
            self.messages.append({
                "role": "system",
                "content": system_prompt
            })

        print("Model loaded successfully.")

    def chat(self, user_input: str, stream: bool = True) -> str:
        """
        Send a message and get a response.

        Args:
            user_input: User's message
            stream: Whether to stream the response

        Returns:
            Assistant's response text
        """
        self.messages.append({"role": "user", "content": user_input})
        self._manage_context()

        start_time = time.time()

        if stream:
            response_text = self._stream_response()
        else:
            response_text = self._generate_response()

        generation_time = time.time() - start_time

        self.messages.append({
            "role": "assistant",
            "content": response_text
        })

        prompt_tokens = self._estimate_tokens(user_input)
        completion_tokens = self._estimate_tokens(response_text)
        self.stats.add_turn(prompt_tokens, completion_tokens, generation_time)

        return response_text

    def _generate_response(self) -> str:
        """Generate complete response without streaming."""
        output = self.model.create_chat_completion(
            messages=self.messages,
            max_tokens=self.sampling.max_tokens,
            temperature=self.sampling.temperature,
            top_p=self.sampling.top_p,
            top_k=self.sampling.top_k,
            repeat_penalty=self.sampling.repeat_penalty
        )
        return output['choices'][0]['message']['content']

    def _stream_response(self) -> str:
        """Stream response token by token."""
        stream = self.model.create_chat_completion(
            messages=self.messages,
            max_tokens=self.sampling.max_tokens,
            temperature=self.sampling.temperature,
            top_p=self.sampling.top_p,
            top_k=self.sampling.top_k,
            repeat_penalty=self.sampling.repeat_penalty,
            stream=True
        )

        full_response = []
        for chunk in stream:
            delta = chunk['choices'][0]['delta']
            if 'content' in delta:
                content = delta['content']
                print(content, end='', flush=True)
                full_response.append(content)

        print()
        return "".join(full_response)

    def _manage_context(self) -> None:
        """Trim conversation history to fit context window."""
        total_tokens = sum(
            self._estimate_tokens(m['content'])
            for m in self.messages
        )

        while total_tokens > self.n_ctx * 0.8 and len(self.messages) > 2:
            if self.messages[0]['role'] == 'system':
                if len(self.messages) > 2:
                    removed = self.messages.pop(1)
                    if len(self.messages) > 2:
                        self.messages.pop(1)
            else:
                self.messages.pop(0)
                if self.messages:
                    self.messages.pop(0)

            total_tokens = sum(
                self._estimate_tokens(m['content'])
                for m in self.messages
            )

    def _estimate_tokens(self, text: str) -> int:
        """Rough token count estimation."""
        return len(text) // 4 + 1

    def update_sampling(self, **kwargs) -> None:
        """Update sampling parameters."""
        for key, value in kwargs.items():
            if hasattr(self.sampling, key):
                setattr(self.sampling, key, value)
        print(f"Sampling updated: {self.sampling}")

    def clear_history(self) -> None:
        """Clear conversation history, keeping system prompt."""
        system_msgs = [m for m in self.messages if m['role'] == 'system']
        self.messages = system_msgs
        self.stats = ConversationStats()
        print("Conversation history cleared.")

    def get_stats(self) -> ConversationStats:
        """Return conversation statistics."""
        return self.stats


def print_help() -> None:
    """Print available commands."""
    print("\nAvailable commands:")
    print("  /help          - Show this help message")
    print("  /stats         - Show conversation statistics")
    print("  /clear         - Clear conversation history")
    print("  /sampling      - Show current sampling parameters")
    print("  /temp VALUE    - Set temperature (0.0-2.0)")
    print("  /top_p VALUE   - Set top_p (0.0-1.0)")
    print("  /top_k VALUE   - Set top_k (1-100)")
    print("  /repeat VALUE  - Set repeat penalty (1.0-2.0)")
    print("  /quit          - Exit the chat")
    print()


def run_interactive_chat(bot: LlamaChatbot) -> None:
    """Run the interactive chat loop."""
    print("\n" + "=" * 60)
    print("LlamaCPP Advanced Chat")
    print("=" * 60)
    print(f"Sampling: {bot.sampling}")
    print("Type /help for commands")
    print("-" * 60)

    while True:
        try:
            user_input = input("\nYou: ").strip()

            if not user_input:
                continue

            if user_input.startswith('/'):
                command = user_input.split()[0].lower()
                args = user_input.split()[1:] if len(user_input.split()) > 1 else []

                if command == '/quit':
                    print(bot.stats.summary())
                    print("\nGoodbye!")
                    break

                elif command == '/help':
                    print_help()

                elif command == '/stats':
                    print(bot.stats.summary())

                elif command == '/clear':
                    bot.clear_history()

                elif command == '/sampling':
                    print(f"Current sampling: {bot.sampling}")

                elif command == '/temp' and args:
                    bot.update_sampling(temperature=float(args[0]))

                elif command == '/top_p' and args:
                    bot.update_sampling(top_p=float(args[0]))

                elif command == '/top_k' and args:
                    bot.update_sampling(top_k=int(args[0]))

                elif command == '/repeat' and args:
                    bot.update_sampling(repeat_penalty=float(args[0]))

                else:
                    print(f"Unknown command: {command}. Type /help for commands.")

                continue

            print("Assistant: ", end="", flush=True)
            bot.chat(user_input, stream=True)

        except KeyboardInterrupt:
            print(bot.stats.summary())
            print("\nGoodbye!")
            break

        except Exception as e:
            print(f"\nError: {e}")


def run_demo_mode(bot: LlamaChatbot) -> None:
    """Run demonstration with predefined conversation."""
    print("\n" + "=" * 60)
    print("Demo Mode: Multi-turn Conversation")
    print("=" * 60)
    print(f"Sampling: {bot.sampling}")
    print("-" * 60)

    demo_messages = [
        "What is recursion in programming?",
        "Can you show me a simple Python example?",
        "How would you optimize that for large numbers?"
    ]

    for user_msg in demo_messages:
        print(f"\nYou: {user_msg}")
        print("Assistant: ", end="", flush=True)
        bot.chat(user_msg, stream=True)

    print(bot.stats.summary())


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='LlamaCPP Advanced Chat'
    )
    parser.add_argument(
        '--model', type=str, required=True,
        help='Path to GGUF model file'
    )
    parser.add_argument(
        '--n_ctx', type=int, default=4096,
        help='Context window size'
    )
    parser.add_argument(
        '--n_gpu_layers', type=int, default=0,
        help='Number of GPU layers'
    )
    parser.add_argument(
        '--demo', action='store_true',
        help='Run in demo mode instead of interactive'
    )

    args = parser.parse_args()

    try:
        bot = LlamaChatbot(
            model_path=args.model,
            n_ctx=args.n_ctx,
            n_gpu_layers=args.n_gpu_layers,
            system_prompt="You are a helpful, knowledgeable assistant."
        )

        if args.demo:
            run_demo_mode(bot)
        else:
            run_interactive_chat(bot)

    except FileNotFoundError:
        print(f"Error: Model file not found at {args.model}")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
