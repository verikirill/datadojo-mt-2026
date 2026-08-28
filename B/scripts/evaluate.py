import argparse
import json
import os
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from peft import PeftModel
import sacrebleu

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_model_name = "facebook/nllb-200-distilled-600M"
    weights_dir = "weights"
    
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if "abk_Cyrl" not in tokenizer.get_vocab():
        tokenizer.add_special_tokens({"additional_special_tokens": ["abk_Cyrl"]})
    tokenizer.src_lang = "rus_Cyrl"
    tokenizer.tgt_lang = "abk_Cyrl"
    
    model = AutoModelForSeq2SeqLM.from_pretrained(base_model_name)
    model.resize_token_embeddings(len(tokenizer))
    if os.path.exists(weights_dir) and os.listdir(weights_dir):
        model = PeftModel.from_pretrained(model, weights_dir)
        
    model.to(device)
    model.eval()
    
    with open("data/val.json", "r", encoding="utf-8") as f:
        val_data = json.load(f)
        
    if args.limit:
        val_data = val_data[:args.limit]
        
    preds = []
    refs = []
    
    tgt_lang_id = tokenizer.convert_tokens_to_ids("abk_Cyrl")
    
    print(f"Translating {len(val_data)} validation sentences...")
    with torch.no_grad():
        for i, item in enumerate(val_data):
            ru_text = item["ru"]
            inputs = tokenizer(ru_text, return_tensors="pt").to(device)
            outputs = model.generate(
                **inputs,
                forced_bos_token_id=tgt_lang_id,
                max_new_tokens=128
            )
            pred = tokenizer.decode(outputs[0], skip_special_tokens=True)
            preds.append(pred)
            refs.append(item["ab"])
            
            if (i + 1) % 50 == 0:
                print(f"Processed {i+1}/{len(val_data)}")
                
    bleu = sacrebleu.corpus_bleu(preds, [refs])
    print(f"Validation BLEU Score: {bleu.score:.4f}")
    
    with open("experiments.md", "a", encoding="utf-8") as f:
        f.write(f"\n- **Validation Run**: BLEU = {bleu.score:.4f} (calculated on {len(val_data)} pairs)\n")

if __name__ == "__main__":
    main()
