#!/usr/bin/env python3

import sys
import json
import os

def check_vocabulary():
    print("--- Vocabulary Sanity Check ---")
    
    token_to_find = 1636
    vocab_file = os.path.join('engine_bfloat16', 'decoder', 'vocab.json')

    if not os.path.exists(vocab_file):
        print(f"ERROR: Vocabulary file not found at '{vocab_file}'")
        return

    print(f"Loading vocabulary from: '{vocab_file}'")
    with open(vocab_file, 'r') as jfp:
        vocab = json.load(jfp)

    if 'tokens' not in vocab:
        print("ERROR: 'tokens' key not found in vocabulary file.")
        return

    token_buckets = vocab['tokens'].keys()
    print(f"Found token buckets: {list(token_buckets)}")

    # Replicate the logic from CanaryTokenizer to build the final id->token map
    id_to_token_map = {}
    for bucket in token_buckets:
        id_to_token_map.update({int(k): v for k, v in vocab['tokens'][bucket].items()})

    print(f"Total tokens loaded: {len(id_to_token_map)}")

    # Check for the problematic token
    if token_to_find in id_to_token_map:
        print(f"SUCCESS: Token ID {token_to_find} was found!")
        print(f"Token: '{id_to_token_map[token_to_find]}'")
    else:
        print(f"FAILURE: Token ID {token_to_find} is MISSING from the vocabulary.")
        print("This strongly suggests that 'vocab.json' is stale or was generated with the old, flawed script.")
        print("Please ensure you have deleted the old checkpoints and engine files before re-running convert_checkpoint.py.")

    print("--- End of Check ---")


if __name__ == "__main__":
    check_vocabulary()
