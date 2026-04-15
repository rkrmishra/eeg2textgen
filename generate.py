"""
generate.py — Run inference with a trained EEG-LLM model.

Loads a saved projection + LoRA adapter, generates text descriptions
from EEG test samples, and writes a CSV report.

Usage:
    python generate.py \
        --foundation_dir pth/CSBrain.pth \
        --projection_dir pth_downtasks/eeg_llm_bcic_new/projection_epoch1.pth \
        --lora_dir pth_downtasks/eeg_llm_bcic_new/lora_epoch1 \
        --datasets_dir data/BCICIV2a/processed_lmdb \
        --downstream_dataset BCICIV2a \
        --report_path results/test_report.csv
"""

import argparse
import csv
import os
import random

import numpy as np
import torch
from tqdm import tqdm

from datasets.bciciv2a_llm_dataset import (
    LoadDataset as BCICDataset,
    BCIC_LABEL_MAP,
    MI_KEYWORDS,
)
from models.eeg_llm import EEGLanguageModel
from utils.util import get_device


BCIC_LABEL_TEXTS = {0: "left hand", 1: "right hand", 2: "feet", 3: "tongue"}


def setup_seed(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True


def load_model(params) -> EEGLanguageModel:
    """Build model and load saved weights."""
    from peft import PeftModel

    model = EEGLanguageModel(params)
    device = next(model.parameters()).device

    state = torch.load(params.projection_dir, map_location=device)
    if 'projection' in state:
        model.eeg_projection.load_state_dict(state['projection'])
        if 'token_reducer' in state:
            model.token_reducer.load_state_dict(state['token_reducer'])
    else:
        model.eeg_projection.load_state_dict(state)
    print(f"Loaded projection from {params.projection_dir}")

    model.llm = PeftModel.from_pretrained(model.llm, params.lora_dir)
    print(f"Loaded LoRA adapter from {params.lora_dir}")

    model.eval()
    return model


def extract_label(text: str) -> int:
    """Map generated text to a class label via keyword matching."""
    best_label = -1
    best_count = 0
    for label_id, keywords in MI_KEYWORDS.items():
        count = sum(1 for kw in keywords if kw in text.lower())
        if count > best_count:
            best_count = count
            best_label = label_id
    return best_label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cuda', type=int, default=0)
    parser.add_argument('--downstream_dataset', type=str, default='BCICIV2a')
    parser.add_argument('--datasets_dir', type=str, required=True)
    parser.add_argument('--num_of_classes', type=int, default=4)
    parser.add_argument('--model_dir', type=str, default='pth_downtasks/eeg_llm_bcic')
    parser.add_argument('--foundation_dir', type=str, default='pth/CSBrain.pth')
    parser.add_argument('--projection_dir', type=str,
                        default='pth_downtasks/eeg_llm_bcic/best_projection.pth')
    parser.add_argument('--lora_dir', type=str,
                        default='pth_downtasks/eeg_llm_bcic/best_lora')
    parser.add_argument('--llm_model_name', type=str,
                        default='TinyLlama/TinyLlama-1.1B-Chat-v1.0')
    parser.add_argument('--llm_dim', type=int, default=2048)
    parser.add_argument('--lora_rank', type=int, default=8)
    parser.add_argument('--lora_alpha', type=int, default=16)
    parser.add_argument('--max_target_len', type=int, default=128)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--n_layer', type=int, default=12)
    parser.add_argument('--use_pretrained_weights', action='store_true', default=True)
    parser.add_argument('--temporal_pool_stride', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_samples', type=int, default=-1,
                        help='Number of test samples to evaluate (-1 = full test set)')
    parser.add_argument('--report_path', type=str, default='test_report.csv',
                        help='Path to write the CSV report')
    params = parser.parse_args()

    setup_seed(params.seed)
    params.device = get_device(params.cuda)
    print(f"Using device: {params.device}")

    print("Loading model...")
    model = load_model(params)
    device = next(model.parameters()).device

    print("Loading test data...")
    load_dataset = BCICDataset(params, model.tokenizer)
    data_loaders = load_dataset.get_data_loader()
    test_loader = data_loaders['test']

    rows = []
    correct = 0
    total = 0

    print("\nRunning inference on test set...\n")
    for batch in tqdm(test_loader, desc="Generating"):
        if params.num_samples != -1 and total >= params.num_samples:
            break

        generated_texts = model.generate(
            eeg_data=batch['eeg_data'].to(device),
            prompt_ids=batch['prompt_ids'].to(device),
            prompt_mask=batch['prompt_mask'].to(device),
            max_new_tokens=128,
        )

        for text, true_label in zip(generated_texts, batch['label_ids'].tolist()):
            if params.num_samples != -1 and total >= params.num_samples:
                break

            pred_label = extract_label(text)
            correct_text = BCIC_LABEL_MAP[true_label][0]
            is_correct = (pred_label == true_label)
            if is_correct:
                correct += 1
            total += 1

            rows.append({
                'Correct Label':     true_label,
                'Predicted Label':   pred_label,
                'Correct Text':      correct_text,
                'Predicted Text':    text.strip(),
                'Correct or Incorrect': 'Correct' if is_correct else 'Incorrect',
            })

        if params.device.type == 'mps':
            torch.mps.empty_cache()
        elif params.device.type == 'cuda':
            torch.cuda.empty_cache()

    # ── Write CSV ──────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(params.report_path) or '.', exist_ok=True)
    fieldnames = ['Correct Label', 'Predicted Label', 'Correct Text',
                  'Predicted Text', 'Correct or Incorrect']
    with open(params.report_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    acc = correct / total if total > 0 else 0
    print(f"\nResults  : {correct}/{total} correct  ({acc:.2%} accuracy)")
    print(f"CSV saved: {params.report_path}")


if __name__ == '__main__':
    main()