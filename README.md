TinyGPT Foundations: Bigram to Positional Embeddings
Overview
This repository documents the step-by-step architectural evolution of building a Generative Pre-trained Transformer (GPT) from scratch using PyTorch. It captures the crucial transition from a naive Bigram probability model to a continuous vector-space model equipped with positional awareness.

The models are trained on the tinyshakespeare dataset, learning to generate Shakespearean text character by character.

🚧 Current Status: Work in Progress 🚧
Note: This project is currently incomplete. While the data pipeline, token embeddings, positional embeddings, and training loops are fully functional, the model architecture stops right before the implementation of self-attention. It serves as the foundational setup for a Transformer, but does not yet contain the core "communication" blocks of a true GPT.

What is currently missing (Next Steps):

Self-Attention Mechanism: Implementing the mathematical "communication" phase where tokens look at each other to gather context (Queries, Keys, and Values).

Multi-Head Attention: Running multiple self-attention operations in parallel.

Feed-Forward Layers: Adding the computation phase after tokens have gathered context.

Transformer Blocks: Wrapping the attention and feed-forward layers into sequential blocks with residual connections and layer normalization.

The ultimate goal of this repository is to implement these missing blocks and scale the architecture into a fully functional mini-Transformer.

Repository Structure
1. The Pure Bigram Baseline (tinygpt.ipynb)
This Jupyter Notebook implements the simplest possible character-level language model.

Architecture: Uses a single nn.Embedding(vocab, vocab) table.

Mechanism: The model predicts the next character by looking only at the immediate preceding character, acting as a direct probability lookup table.

Output: While it learns basic formatting (like spaces and capitalization), the generated text is largely phonetic gibberish (Nx:yrcHRZvwTh 3l'nek$wZv...), highlighting the limitations of a model with no structural context.

2. The Bridge to Self-Attention (training.py)
This Python script upgrades the baseline model by introducing the necessary dimensions and parameters required for future Transformer blocks.

Token Embeddings: Upgrades the lookup table to nn.Embedding(vocab, n_embed), projecting characters into a 32-dimensional continuous vector space.

Positional Embeddings: Introduces nn.Embedding(context_glob, n_embed). Since self-attention has no inherent concept of order, this layer injects positional information into the tokens so the model knows where each character is located within the 8-character context window.

Language Modeling Head: Adds a final nn.Linear(n_embed, vocab) layer to project the 32-dimensional hidden states back into the 65-character vocabulary space for the final softmax prediction.

Training Loop: Implements the AdamW optimizer and mini-batch generation to train the network over 100,000 steps, showing a clear decrease in Cross-Entropy loss.

Dataset
The models are trained on a 1-million-character text file of Shakespeare's works (input.txt). The text is tokenized at the character level, resulting in a vocabulary size of 65 unique characters.

Quick Start
To run the upgraded positional embedding model and generate text:

Ensure PyTorch is installed in your environment.

Run the training script:

Bash
python training.py
(Note: The script will automatically download the input.txt dataset if it is not present in the directory).

Would you like me to help you draft the actual self-attention mathematics (the Queries, Keys, and Values matrix multiplications) so you can start building the next file for this project?
