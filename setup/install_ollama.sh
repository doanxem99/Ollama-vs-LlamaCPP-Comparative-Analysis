#!/bin/bash
# Installation script for Ollama
# Supports Linux (Ubuntu/Debian)

echo "============================================"
echo "Installing Ollama"
echo "============================================"

# Check if Ollama is already installed
if command -v ollama &> /dev/null; then
    echo "Ollama is already installed!"
    ollama --version
    exit 0
fi

# Install Ollama using official installation script
echo "Downloading and installing Ollama..."
curl -fsSL https://ollama.com/install.sh | sh

# Verify installation
if command -v ollama &> /dev/null; then
    echo ""
    echo "✓ Ollama installed successfully!"
    ollama --version

    echo ""
    echo "============================================"
    echo "Next steps:"
    echo "1. Start Ollama service: ollama serve"
    echo "2. Pull a model: ollama pull llama2:7b"
    echo "3. Test it: ollama run llama2:7b"
    echo "============================================"
else
    echo "✗ Installation failed. Please check the error messages above."
    exit 1
fi
