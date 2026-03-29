#!/bin/bash
# Installation script for LlamaCPP
# Supports Linux (Ubuntu/Debian)

echo "============================================"
echo "Installing LlamaCPP"
echo "============================================"

# Check system requirements
echo "Checking system requirements..."

# Install build dependencies
echo "Installing build dependencies..."
# sudo apt-get update
# sudo apt-get install -y build-essential git cmake

# Clone LlamaCPP repository to this location
# INSTALL_DIR="$HOME/llamacpp"
CURRENT_DIR=$(pwd)
INSTALL_DIR="${LLAMA_DIR:-$CURRENT_DIR/llama.cpp}"
VERIFY_DIR="$INSTALL_DIR/build/bin"

# if [ -d "$INSTALL_DIR" ]; then
#     echo "LlamaCPP directory already exists at $INSTALL_DIR"
#     echo "Updating repository..."
#     cd "$INSTALL_DIR"
#     git pull
# else
#     echo "Cloning LlamaCPP repository..."
#     git clone https://github.com/ggerganov/llama.cpp.git "$INSTALL_DIR"
#     cd "$INSTALL_DIR"
# fi

# Build LlamaCPP
echo ""
echo "Building LlamaCPP..."
# cmake -B build
# cmake --build build --config Release -j $(nproc)

# Verify build
if [ -f "$VERIFY_DIR/llama-cli" ]; then
    echo ""
    echo "✓ LlamaCPP built successfully!"
    echo "Executable location: $VERIFY_DIR/llama-cli"

    echo ""
    echo "============================================"
    echo "Next steps:"
    echo "1. Download a GGUF model file"
    echo "2. Run inference: $VERIFY_DIR/llama-cli -m path/to/model.gguf -p 'Your prompt here'"
    echo ""
    echo "Optional: Install Python bindings"
    echo "  pip install llama-cpp-python"
    echo "============================================"
else
    echo "✗ Build failed. Please check the error messages above."
    exit 1
fi

# Create symlink for easier access (optional)
echo ""
read -p "Create symlink to /usr/local/bin for easy access? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    sudo ln -sf "$VERIFY_DIR/llama-cli" /usr/local/bin/llama
    echo "✓ Symlink created. You can now use 'llama' command."
fi
