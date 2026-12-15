# LLM from scratch

My first language model experiments, November 2024 to January 2025. I started by fine-tuning GPT-2 and ended by designing a 2.8 billion parameter model that never trained. The code is unchanged, bugs included, except that I removed the ChatGPT conversations pasted into the `chat_data` scripts.

## The bots

| Folder | What it is | Result |
|---|---|---|
| `chat_data` | First scripts for turning ChatGPT conversations into training data | Not retested |
| `bot_1` | DistilGPT-2 fine-tuned on chat conversations | Not retested |
| `bot_2` | GPT-2 fine-tuned on my own chat messages | Not retested |
| `bot_2_mistral` | Attempts to fine-tune Mistral 7B on an 8 GB GPU | Not retested |
| `early_t5` | Flan-T5 small on customer support data (the script is named after Phi, which I only downloaded) | Not retested |
| `bot_3_t5` | GPT-2 fine-tuned on 27K customer support examples (GPT-2, despite the folder name) | Works for support questions |
| `bot_4_minilm` | MiniLM fine-tune, plus a script that finds the closest support answer | Not retested |
| `bot_5_t5` | Flan-T5 large and ByT5 small on banking support data | Not retested |
| `bot_6_merge` | Two GPT-2 models: customer support and conversation | The conversation model gives short replies; the support model was not retested |
| `bot_7` | 130M parameter transformer trained from scratch on C4 | Trained, but ignores the prompt |
| `bot_7_r` | 2.8B parameter transformer with its own 128K tokenizer | Never trained |

## Sample output

Run again in December 2026 from the saved weights.

**Bot 3**, "I want to cancel my order":
> Just a moment, please. I'm here to assist you with canceling your order.

**Bot 3**, "What is the capital of France?":
> [...] could you please provide me with the {{Tracking Number}} or {{Order Number}}?

**Bot 6 conversation model**, "I want to cancel my order":
> I will not do that.

**Bot 7**, "The capital of France is":
> survived the children-, the. a, can included,. the the application of the

## What went wrong

**Bot 7** learned how common each word is and nothing else. It gives the same next-word probabilities for every prompt I tried. Loss went from 8.01 after epoch 1 to 7.67 after epoch 2, then only to 7.56 by epoch 17.

- The model has no causal mask, so in training it could see the words it was meant to predict.

**Bot 7_r** never got past its random starting weights.

- The weights alone take 11.3 GB, and the GPU had 8 GB. The last training run, on 1 January 2025, ended in repeated out-of-memory errors.
- The checkpoint from 18 December 2024 was saved after every training file had failed. Its weights are untrained.
- It has no causal mask either, and the labels are not shifted. The target was the current word, not the next one.
- `tokenizer_trainer.py` retrains the tokenizer from zero on each file and overwrites the last one. The "checkpoint 200" tokenizer therefore learned from one file, not 200.

## What is not here

Model weights, the C4 dataset ([allenai/c4](https://huggingface.co/datasets/allenai/c4)) and the private chat data behind bots 1 and 2. The scripts use hardcoded Windows paths, so they will not run as they are.
