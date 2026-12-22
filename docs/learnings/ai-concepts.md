# Tokenization
Tokenization in AI is the process of breaking data—like text, images, or audio—into smaller chunks called tokens so a model can turn them into numbers and process them

## How it works

### Overview
When we send a prompt to an LLM, a separate pre-processing tool called a **tokenizer** splits your text into chunks and matches them to a fixed, pre-trained dictionary (vocabulary) to convert them into numbers. Because neural networks only understand math, this pipeline bridges human language and machine computation

Think of tokenization as turning language into Lego blocks. Each block (token) represents a small, well-defined piece of the whole. By snapping these blocks together in different ways, the model can build meaning, generate new sentences or understand context. Just as Lego blocks allow many different creations from a finite set of pieces, tokens give AI the flexibility to interpret and generate a vast range of human language.

#### Tokenization vs Embedding 
Your query does not need to be tokenized by the LLM before it can reach the vector database. The retrieval pipeline independently converts the query into an embedding.
Question 11: [Link](https://chatgpt.com/share/6b15a080-946c-83ea-932c-2ac1270513dd)

### Process
- Splitting into chunks: A tokenizer splits input into whole words, word pieces (subwords), or single characters using rules like **Byte Pair Encoding (BPE)**. For example, a long or rare word like "tokenization" often splits into "token" and "ization"

- Mapping to IDs: Each token is matched to a number in the model's vocabulary (a token ID), then converted into a numerical vector so the model can track meaning and context.   

- Generating output: The model predicts the next token IDs one step at a time, and a detokenizer turns those numbers back into readable text or media.

### Calculate no. of tokens
Roughly  
    ```
    tokens = characters / 4 
    ``` 

It is an informal **rule of thumb** widely used across generative AI—including by OpenAI and Google AI Studio—to estimate English text length without running a tokenizer

Why it is rough figure ?
- Tokenizer-dependent: Actual token counts depend on the specific model and tokenizer (such as Byte-Pair Encoding or SentencePiece) and the exact vocabulary trained for that model.

- Language and formatting shifts: About 4 characters per token applies roughly to standard English text. Code, emojis, non-Latin scripts, and unusual formatting often average fewer or more characters per token.

- Exact counts require a tokenizer: Because it is only an approximation, developers and applications use a model's actual tokenizer or token-counting API when exact context limits or billing counts matter.

References
1. https://nebius.com/blog/posts/how-tokenizers-work-in-ai-models
____

# Evaluations

A deterministic check is one where the same input always gives the same answer, because it follows fixed rules with no model or human judgment involved.

## Golden Dataset
A small, trusted list of test questions. Each one is a situation a user might type, plus the dialogue ids that would be a good answer.