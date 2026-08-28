"""Phase 1 / idea.md §3: полный SentencePiece merge (настоящий vocab-fix).

1) Обучить SP на 1.47M абхазского моно (vocab=16k, char_coverage=1.0).
2) Влить новые куски в SPM NLLB через protobuf (старые id не сдвигаются).
3) Собрать NllbTokenizer на расширенном SPM + добавить abk_Cyrl.
4) resize + mean-init эмбеддингов, warm-start abk_Cyrl<-rus_Cyrl.
5) ACCEPTANCE: UNK-rate на моно ~0, все спец-буквы эмитятся (не <unk>).

Выход: models/base_ext (модель+токенизатор, готово к Phase-1 обучению).
CPU. Запуск: uv run python phase1_sp_merge.py
"""
import os
import unicodedata

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import sentencepiece as spm
import torch
from sentencepiece import sentencepiece_model_pb2 as spb
from transformers import AutoModelForSeq2SeqLM, NllbTokenizer

NLLB = "facebook/nllb-200-distilled-600M"
MONO = "data/abkhaz_mono.txt"
SP_PREFIX = "tokenizer/abk_sp"
EXT_SPM = "tokenizer/nllb_extended.model"
TOK_DIR = "tokenizer/nllb_ext_tok"
OUT_DIR = "models/base_ext"
VOCAB = 16000
SPEC = "ҭԥҵҟӡҩҿӷҷҽқҳҕҧә"


def train_sp():
    os.makedirs("tokenizer", exist_ok=True)
    if os.path.exists(f"{SP_PREFIX}.model"):
        print("[sp] already trained, skip")
        return
    print(f"[sp] training SP vocab={VOCAB} char_coverage=1.0 on mono ...", flush=True)
    spm.SentencePieceTrainer.train(
        input=MONO, model_prefix=SP_PREFIX, vocab_size=VOCAB,
        model_type="unigram", character_coverage=1.0, num_threads=4,
        input_sentence_size=1_470_000, shuffle_input_sentence=True,
    )
    print("[sp] done", flush=True)


def merge_spm():
    from transformers import AutoTokenizer
    nllb_tok = AutoTokenizer.from_pretrained(NLLB, use_fast=False)
    old = spb.ModelProto(); old.ParseFromString(open(nllb_tok.vocab_file, "rb").read())
    new = spb.ModelProto(); new.ParseFromString(open(f"{SP_PREFIX}.model", "rb").read())
    old_pieces = {p.piece for p in old.pieces}
    added = 0
    for p in new.pieces:
        if p.piece in old_pieces:
            continue
        np_ = old.pieces.add(); np_.piece = p.piece; np_.score = 0.0
        added += 1
    open(EXT_SPM, "wb").write(old.SerializeToString())
    print(f"[merge] added {added} pieces, total {len(old.pieces)} -> {EXT_SPM}", flush=True)
    return added


def build_tok():
    import shutil
    from transformers import AutoTokenizer
    # transformers 5.9: грузим SLOW NllbTokenizer (есть vocab_file), сохраняем,
    # подменяем его SPM нашим расширенным, перезагружаем из папки.
    tok = AutoTokenizer.from_pretrained(NLLB, use_fast=False)
    tok.save_pretrained(TOK_DIR)
    # имя файла SPM внутри сохранённой папки
    spm_name = os.path.basename(tok.vocab_file)
    shutil.copy(EXT_SPM, os.path.join(TOK_DIR, spm_name))
    # КРИТИЧНО: снести tokenizer.json (fast-формат), иначе он перекроет наш SPM
    tj = os.path.join(TOK_DIR, "tokenizer.json")
    if os.path.exists(tj):
        os.remove(tj)
    # перезагрузка с расширенным SPM
    tok = AutoTokenizer.from_pretrained(TOK_DIR, use_fast=False)
    existing = list(getattr(tok, "additional_special_tokens", None) or [])
    if "abk_Cyrl" not in existing:
        tok.add_special_tokens({"additional_special_tokens": existing + ["abk_Cyrl"]})
    tok.save_pretrained(TOK_DIR)
    # save_pretrained заново кладёт tokenizer.json (старый fast) и может потерять .model:
    # принудительно восстанавливаем расширенный .model и сносим tokenizer.json
    shutil.copy(EXT_SPM, os.path.join(TOK_DIR, spm_name))
    tj = os.path.join(TOK_DIR, "tokenizer.json")
    if os.path.exists(tj):
        os.remove(tj)
    # финальная перезагрузка-проверка
    tok = AutoTokenizer.from_pretrained(TOK_DIR, use_fast=False)
    abk = tok.convert_tokens_to_ids("abk_Cyrl")
    print(f"[tok] saved -> {TOK_DIR} (vocab={len(tok)}, abk_id={abk})", flush=True)
    return tok


def build_model(tok):
    model = AutoModelForSeq2SeqLM.from_pretrained(NLLB)
    old_vocab = model.get_input_embeddings().weight.shape[0]
    model.resize_token_embeddings(len(tok))
    emb = model.get_input_embeddings().weight.data
    mean_vec = emb[:old_vocab].mean(0)
    emb[old_vocab:] = mean_vec + 0.01 * torch.randn_like(emb[old_vocab:])
    # warm-start языкового токена
    rus_id = tok.convert_tokens_to_ids("rus_Cyrl")
    abk_id = tok.convert_tokens_to_ids("abk_Cyrl")
    if abk_id is not None and abk_id >= 0:
        emb[abk_id] = emb[rus_id].clone()
    # base-letter warm-start одиночных абх. букв от похожих кириллических
    donors = {"ҭ":"т","ԥ":"п","ҵ":"ц","ҟ":"к","ӡ":"з","ҩ":"у","ҿ":"ч","ӷ":"г",
              "ҷ":"ч","ҽ":"ч","қ":"к","ҳ":"х","ҕ":"г","ҧ":"п","ә":"э"}
    unk = tok.unk_token_id
    warm = 0
    for ch, d in donors.items():
        cid = tok.convert_tokens_to_ids(ch)
        dids = [t for t in tok(d, add_special_tokens=False)["input_ids"] if t != unk]
        if cid and cid != unk and dids:
            emb[cid] = emb[dids].mean(0); warm += 1
    model.tie_weights()
    os.makedirs(OUT_DIR, exist_ok=True)
    model.save_pretrained(OUT_DIR); tok.save_pretrained(OUT_DIR)
    # как и в build_tok: восстановить расширенный .model, снести tokenizer.json
    import shutil
    shutil.copy(EXT_SPM, os.path.join(OUT_DIR, "sentencepiece.bpe.model"))
    tj = os.path.join(OUT_DIR, "tokenizer.json")
    if os.path.exists(tj):
        os.remove(tj)
    print(f"[model] resize {old_vocab}->{len(tok)}, warm-started {warm} letters -> {OUT_DIR}", flush=True)


def acceptance(tok):
    unk = tok.unk_token_id
    sample = unicodedata.normalize("NFC", open(MONO, encoding="utf-8").read(200_000))
    ids = tok(sample, add_special_tokens=False)["input_ids"]
    rate = sum(i == unk for i in ids) / len(ids)
    print(f"\n[ACCEPTANCE 3] UNK-rate on mono = {rate:.5f} (ждём ~0)", flush=True)
    bad = [ch for ch in SPEC if unk in tok(ch, add_special_tokens=False)["input_ids"]]
    print(f"[ACCEPTANCE 3] спец-буквы в <unk>: {bad if bad else 'НЕТ — все эмитятся ✓'}", flush=True)


def main():
    train_sp()
    merge_spm()
    tok = build_tok()
    build_model(tok)
    from transformers import AutoTokenizer
    acceptance(AutoTokenizer.from_pretrained(OUT_DIR, use_fast=False))


if __name__ == "__main__":
    main()
