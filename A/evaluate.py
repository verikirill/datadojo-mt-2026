import json
import os
import sacrebleu
import datetime

def main():
    val_path = "val_ground_truth.json"
    pred_path = "output.json"
    
    if not os.path.exists(val_path):
        print(f"Error: {val_path} not found.")
        return
    if not os.path.exists(pred_path):
        print(f"Error: {pred_path} not found.")
        return
        
    with open(val_path, "r", encoding="utf-8") as f:
        val_data = json.load(f)
    with open(pred_path, "r", encoding="utf-8") as f:
        pred_data = json.load(f)
        
    val_dict = {item["rid"]: item["translation"] for item in val_data}
    pred_dict = {item["rid"]: item["translation"] for item in pred_data}
    
    bleu_scores = []
    
    common_rids = sorted(list(set(val_dict.keys()) & set(pred_dict.keys())))
    if not common_rids:
        print("Error: No matching rids found between prediction and ground truth.")
        return
        
    print(f"Calculating BLEU for {len(common_rids)} matching rids...")
    for rid in common_rids:
        ref = val_dict[rid]
        pred = pred_dict[rid]
        
        # sacrebleu.sentence_bleu expects hypothesis string and references list
        # We can use sentence_bleu which provides smoothing
        score = sacrebleu.sentence_bleu(pred, [ref]).score
        bleu_scores.append(score)
        print(f"rid {rid} | BLEU: {score:.4f}")
        print(f"  Ref : {ref}")
        print(f"  Pred: {pred}\n")
        
    avg_bleu = sum(bleu_scores) / len(bleu_scores)
    print(f"Average BLEU Score: {avg_bleu:.4f}")
    
    # Save to experiments.md
    exp_file = "experiments.md"
    header_needed = not os.path.exists(exp_file)
    
    with open(exp_file, "a", encoding="utf-8") as f:
        if header_needed:
            f.write("# Experiments Log\n\n")
            f.write("| Date | Run Details | Avg BLEU | VRAM (GB) | Remarks |\n")
            f.write("| --- | --- | --- | --- | --- |\n")
            
        date_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        f.write(f"| {date_str} | smart prompting gemma-4-E2B-it | {avg_bleu:.4f} | - | Test run |\n")
        
if __name__ == "__main__":
    main()
