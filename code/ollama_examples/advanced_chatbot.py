"""
Advanced Chatbot with Ollama

This script demonstrates an advanced chatbot implementation with:
1. Conversation history management
2. Multi-turn conversations with context preservation
3. Conversation statistics tracking
4. System prompt customization
5. Interactive and demo modes

Requirements:
- Ollama must be installed and running
- At least one model pulled (e.g., llama2, mistral)

Usage:
    python advanced_chatbot.py           # Run demo mode
    python advanced_chatbot.py -i        # Run interactive mode
"""

import ollama
import sys
import time
from typing import List, Dict, Optional
from dataclasses import dataclass, field


@dataclass
class ConversationStats:
    """Tracks statistics for a conversation session."""
    total_turns: int = 0
    total_user_tokens: int = 0
    total_assistant_tokens: int = 0
    total_response_time: float = 0.0
    start_time: float = field(default_factory=time.time)

    def add_turn(self, user_msg: str, assistant_msg: str, response_time: float) -> None:
        """Record statistics for a conversation turn."""
        self.total_turns += 1
        self.total_user_tokens += len(user_msg.split())
        self.total_assistant_tokens += len(assistant_msg.split())
        self.total_response_time += response_time

    def summary(self) -> str:
        """Generate a statistics summary."""
        avg_response = (
            self.total_response_time / self.total_turns
            if self.total_turns > 0 else 0
        )
        session_duration = time.time() - self.start_time

        return (
            f"\nConversation Statistics:\n"
            f"  Total turns: {self.total_turns}\n"
            f"  User words: ~{self.total_user_tokens}\n"
            f"  Assistant words: ~{self.total_assistant_tokens}\n"
            f"  Avg response time: {avg_response:.2f}s\n"
            f"  Session duration: {session_duration:.1f}s"
        )


class OllamaChatbot:
    """
    An advanced chatbot class with conversation history management.

    Features:
    - Maintains conversation history for context
    - Supports custom system prompts
    - Tracks conversation statistics
    - Provides streaming and non-streaming responses
    """

    def __init__(
        self,
        model: str = "llama2",
        system_prompt: Optional[str] = None,
        max_history: int = 50
    ):
        """
        Initialize the chatbot.

        Args:
            model: Ollama model to use
            system_prompt: Optional system prompt to set behavior
            max_history: Maximum conversation turns to retain
        """
        self.model = model
        self.max_history = max_history
        self.messages: List[Dict[str, str]] = []
        self.stats = ConversationStats()

        if system_prompt:
            self.messages.append({
                "role": "system",
                "content": system_prompt
            })

    def chat(self, user_input: str, stream: bool = False) -> str:
        """
        Send a message and get a response.

        Args:
            user_input: User's message
            stream: Whether to stream the response

        Returns:
            Assistant's response
        """
        self.messages.append({"role": "user", "content": user_input})
        self._trim_history()

        start_time = time.time()

        try:
            if stream:
                response_text = self._stream_response()
            else:
                response = ollama.chat(
                    model=self.model,
                    messages=self.messages
                )
                response_text = response['message']['content']

            response_time = time.time() - start_time

            self.messages.append({
                "role": "assistant",
                "content": response_text
            })

            self.stats.add_turn(user_input, response_text, response_time)

            return response_text

        except ollama.ResponseError as e:
            error_msg = f"Error: {e}"
            self.messages.pop()  # Remove failed user message
            return error_msg

    def _stream_response(self) -> str:
        """Stream response and return full text."""
        stream = ollama.chat(
            model=self.model,
            messages=self.messages,
            stream=True
        )

        full_response = []
        for chunk in stream:
            content = chunk['message']['content']
            print(content, end='', flush=True)
            full_response.append(content)

        print()
        return "".join(full_response)

    def _trim_history(self) -> None:
        """Trim conversation history to max_history turns."""
        # Keep system message if present
        system_msgs = [m for m in self.messages if m['role'] == 'system']
        other_msgs = [m for m in self.messages if m['role'] != 'system']

        # Keep last max_history * 2 messages (user + assistant pairs)
        if len(other_msgs) > self.max_history * 2:
            other_msgs = other_msgs[-(self.max_history * 2):]

        self.messages = system_msgs + other_msgs

    def clear_history(self) -> None:
        """Clear conversation history, keeping system prompt if set."""
        system_msgs = [m for m in self.messages if m['role'] == 'system']
        self.messages = system_msgs
        self.stats = ConversationStats()

    def get_history(self) -> List[Dict[str, str]]:
        """Return the conversation history."""
        return self.messages.copy()

    def get_stats(self) -> ConversationStats:
        """Return conversation statistics."""
        return self.stats


def run_demo_mode(model: str) -> None:
    """
    Run the chatbot in demo mode with predefined conversation.

    Args:
        model: Ollama model to use
    """
    print(f"\n{'='*60}")
    print("Demo Mode: Multi-turn Conversation")
    print(f"{'='*60}")
    print(f"Model: {model}")
    print("-" * 60)

    bot = OllamaChatbot(
        model=model,
        system_prompt="You are a helpful assistant that provides clear, concise answers."
    )

    demo_conversation = [
        "What is Python?",
        "What are its main use cases?",
        "Which one would you recommend for a beginner?",
        "Can you summarize what we discussed?"
    ]

    for user_input in demo_conversation:
        print(f"\nUser: {user_input}")
        print(f"Assistant: ", end="")
        response = bot.chat(user_input, stream=True)

    print(bot.stats.summary())


def run_interactive_mode(model: str) -> None:
    """
    Run the chatbot in interactive mode.

    Args:
        model: Ollama model to use
    """
    print(f"\n{'='*60}")
    print("Interactive Mode")
    print(f"{'='*60}")
    print(f"Model: {model}")
    print("Commands: 'quit' to exit, 'clear' to reset, 'stats' for statistics")
    print("-" * 60)

    bot = OllamaChatbot(
        model=model,
        system_prompt="You are a helpful assistant."
    )

    while True:
        try:
            user_input = input("\nYou: ").strip()

            if not user_input:
                continue

            if user_input.lower() == 'quit':
                print(bot.stats.summary())
                print("\nGoodbye!")
                break

            if user_input.lower() == 'clear':
                bot.clear_history()
                print("Conversation cleared.")
                continue

            if user_input.lower() == 'stats':
                print(bot.stats.summary())
                continue

            print("Assistant: ", end="")
            bot.chat(user_input, stream=True)

        except KeyboardInterrupt:
            print(bot.stats.summary())
            print("\nGoodbye!")
            break


def main():
    """
    Main function to run the chatbot.
    """
    print("\nOllama Advanced Chatbot")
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

        # Check for interactive mode flag
        if len(sys.argv) > 1 and sys.argv[1] in ['-i', '--interactive']:
            run_interactive_mode(available_model)
        else:
            run_demo_mode(available_model)

        print(f"\n{'='*60}")
        print("Chatbot session completed!")
        print(f"{'='*60}\n")

    except Exception as e:
        print(f"\nError: {e}")
        print("Make sure Ollama is installed and running.")
        print("Start Ollama with: ollama serve")


if __name__ == "__main__":
    main()
