#!/usr/bin/env python3

import sys
import json
import os

# Add current directory to path
sys.path.append('.')

def test_prompt_generation():
    print("Testing prompt generation...")
    
    # Read the vocab file directly
    vocab_file = os.path.join('engine_bfloat16', 'decoder', 'vocab.json')
    with open(vocab_file, 'r') as jfp:
        vocab = json.load(jfp)
    
    # Extract language tokens
    spl_tokens = vocab['tokens']['spl_tokens']
    lang_tokens = {}
    for k, v in spl_tokens.items():
        if v.startswith('<|') and v.endswith('|>') and len(v) > 4:
            lang_code = v[2:-2]  # Remove <| and |>
            if len(lang_code) == 2 and lang_code.isalpha():
                lang_tokens[lang_code] = int(k)
    
    print(f"Available language codes: {sorted(lang_tokens.keys())}")
    print(f"'en' token ID: {lang_tokens.get('en', 'Not found')}")
    
    # Test manual prompt creation
    # For canary2 format: <|startofcontext|> <|startoftranscript|> <|emo:undefined|> <|en|> <|en|> <|nopnc|> <|noitn|> <|notimestamp|> <|nodiarize|>
    prompt_parts = [
        '<|startofcontext|>',
        '<|startoftranscript|>',
        '<|emo:undefined|>',
        '<|en|>',
        '<|en|>',
        '<|nopnc|>',
        '<|noitn|>',
        '<|notimestamp|>',
        '<|nodiarize|>'
    ]
    
    prompt = ' '.join(prompt_parts)
    print(f"Manual prompt: {prompt}")
    
    # Get token IDs for the prompt
    prompt_token_ids = []
    for part in prompt_parts:
        for k, v in spl_tokens.items():
            if v == part:
                prompt_token_ids.append(int(k))
                break
        else:
            print(f"Warning: Token '{part}' not found in vocabulary")
    
    print(f"Prompt token IDs: {prompt_token_ids}")
    
    # Test if we can decode these IDs back
    decoded_parts = []
    for token_id in prompt_token_ids:
        token_str = spl_tokens.get(str(token_id), f"<unk_{token_id}>")
        decoded_parts.append(token_str)
    
    decoded_prompt = ' '.join(decoded_parts)
    print(f"Decoded prompt: {decoded_prompt}")
    print(f"Prompts match: {prompt == decoded_prompt}")

if __name__ == "__main__":
    test_prompt_generation()