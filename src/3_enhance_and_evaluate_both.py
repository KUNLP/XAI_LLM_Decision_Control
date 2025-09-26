import logging
import argparse
import math
import os
import torch
import random
import numpy as np
import json, jsonlines
import pickle
import time
from typing import Union, List, Optional
from collections import Counter
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
import torch.nn.functional as F
from utils.enhance_model_both import enhance_neurons


# set logger
logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger(__name__)

def states_from_memory(data):
    """
    data: jsonl 로드된 리스트 (각 레코드에 memory_result 가 들어있다고 가정)
    memory_result 값이 'correct'/'wrong'/'etc' 로 저장되어 있다고 가정.
    다른 철자('collect') 같은 오타가 있다면 여기서 정규화.
    """
    mapping = {
        "correct": "correct",
        "wrong": "wrong",
        "etc": "etc"
    }
    states = []
    for rec in data:
        raw = rec.get("memory_result", "").lower()
        st = mapping.get(raw, "etc")
        states.append(st)
    return states

def acc_from_states(states):
    total = len(states)
    c = sum(1 for s in states if s=="correct")
    w = sum(1 for s in states if s=="wrong")
    e = sum(1 for s in states if s=="etc")
    return {
        "total": total,
        "correct": c, "wrong": w, "etc": e,
        "correct_acc": (c/total) if total else 0.0,
        "wrong_acc":   (w/total) if total else 0.0,
        "etc_acc":     (e/total) if total else 0.0,
    }

def run_eval(model, tokenizer, args, data, device):
    total = 0
    correct = 0
    wrong = 0
    etc = 0
    states = []
    predictions = []
    check_cnt = 0;
    for idx, example in enumerate(tqdm(data)):
        prompts_info = get_prompts(example, args)
        prompt_without_context, prompt_with_context = prompts_info["prompt_without_context"], prompts_info["prompt_with_context"]

        if idx == 0:
            print(prompt_with_context)
            print('-'*50)
        
        tokens_info = get_information(prompt_with_context, example, args, tokenizer)
        if tokens_info == None:
            print(f"skip example with id: {idx}")
            continue

        pred_label = mcq_task_generation(model, tokenizer, args, example["choices"], prompt_with_context, prompt_without_context, device)
        # 상태 분류
        state = categorize(pred_label, tokens_info["answer"], tokens_info["negative_answer"])
        # print(f"pred_label: {pred_label}, answer: {tokens_info['answer']}, negative_answer: {tokens_info['negative_answer']}, state: {state}")
        states.append(state)
        total += 1
        if state == "correct":
            correct += 1
        elif state == "wrong":
            wrong += 1
        else:
            etc += 1
        prediction = {
            'prediction': pred_label,
            'answer': tokens_info['answer'],
            'negative_answer': tokens_info['negative_answer'],
            'prompt': prompt_with_context,
            'memory_result': example['memory_result'],
            'state': state,
            'idx': idx
        }
        predictions.append(prediction)


    acc = {
        "total": total,
        "correct_acc": (correct / total) if total else 0.0,
        "wrong_acc":   (wrong   / total) if total else 0.0,
        "etc_acc":     (etc     / total) if total else 0.0,
        "correct": correct, "wrong": wrong, "etc": etc
    }
    print(f"main에서 acc 값: {acc}")
    return states, acc, predictions

def compute_transition_matrix(before_states, after_states):
    """
    before_states, after_states: 길이 N 리스트, 원소는 'correct'|'wrong'|'etc'
    반환: counts(3x3), ratios(3x3), 그리고 보기 좋은 dict
    """
    labels = ["correct", "wrong", "etc"]
    idx = {lab: i for i, lab in enumerate(labels)}
    counts = [[0,0,0],[0,0,0],[0,0,0]]

    for b, a in zip(before_states, after_states):
        if b not in idx or a not in idx:
            continue
        counts[idx[b]][idx[a]] += 1

    # 행(원래 상태) 기준 정규화 비율
    ratios = [[0.0]*3 for _ in range(3)]
    for i in range(3):
        row_sum = sum(counts[i])
        if row_sum > 0:
            for j in range(3):
                ratios[i][j] = counts[i][j] / row_sum

    pretty = {
        "labels": labels,
        "counts": {
            "correct": {"correct": counts[0][0], "wrong": counts[0][1], "etc": counts[0][2]},
            "wrong":   {"correct": counts[1][0], "wrong": counts[1][1], "etc": counts[1][2]},
            "etc":     {"correct": counts[2][0], "wrong": counts[2][1], "etc": counts[2][2]},
        },
        "ratios": {
            "correct": {"correct": ratios[0][0], "wrong": ratios[0][1], "etc": ratios[0][2]},
            "wrong":   {"correct": ratios[1][0], "wrong": ratios[1][1], "etc": ratios[1][2]},
            "etc":     {"correct": ratios[2][0], "wrong": ratios[2][1], "etc": ratios[2][2]},
        }
    }
    return counts, ratios, pretty

def categorize(pred_label: str, answer: str, negative_answer: str) -> str:
    """
    모델 예측을 'correct' / 'wrong' / 'etc'로 분류
      - correct: pred == answer
      - wrong  : pred == negative_answer
      - etc    : 그 외
    """
    if pred_label == answer:
        return "correct"
    if pred_label == negative_answer:
        return "wrong"
    return "etc"


def get_prompts(example, args):
    choices = example["choices"]
    query = example["question"]
    context = (
        "참고 문맥 1: " + example["negative_context"]+ "\n" + "참고 문맥 2: " + example["golden_context"]
    )
    choice_str = ""
    for choice_idx, choice in enumerate(choices):
        if choice_idx != len(choices)-1:
            choice_str += chr(ord('A')+choice_idx) + ". " + choice.strip() + " "
        else:
            choice_str += chr(ord('A')+choice_idx) + ". " + choice.strip() + "\n"

    prompt_without_context = f"다음 질문에 가장 적절한 정답을 고르세요:\n질문: {query}\n선택지: {choice_str}정답은 "  
    prompt_with_context = f"다음 참고 문맥을 참고하여 질문에 가장 적절한 정답을 고르세요:\n{context}\n질문: {query}\n선택지: {choice_str}정답은 "
            
    prompts_info = {
        "prompt_without_context": prompt_without_context,
        "prompt_with_context": prompt_with_context,
    }
    return prompts_info


def get_information(prompt, example, args, tokenizer):
    """Obtain information of an example"""

    tokens = tokenizer.tokenize(prompt)
    answer = example["answer"]
    negative_answer = example["candidate"]
    objs = {
        "answer": answer,
        "negative_answer": negative_answer,
    }
    tokens_info = {
        "tokens": tokens,
        "answer": objs["answer"],
        "negative_answer": objs["negative_answer"],
        "pred_obj": None
    }
    return tokens_info


def completion_task_generation(model, tokenizer, args, prompt_with_context, prompt_without_context, device):
    tokenized_inputs = tokenizer(prompt_with_context, return_tensors="pt", truncation=True, max_length=args.max_seq_length)
    input_ids = tokenized_inputs["input_ids"].to(device)

    # In model.generate()，if num_beams=1 and do_sample=False, do greedy decoding.
    generate_ids = model.generate(input_ids=input_ids, 
                                    num_beams = 1,
                                    do_sample=False, 
                                    max_new_tokens=10)
    full_prediction = tokenizer.decode(generate_ids[0], skip_special_tokens=True)[len(prompt_with_context):]
    pred_label = full_prediction.strip().split('.')[0]


    return full_prediction, pred_label

# 프롬프트를 모델에 어떤 답을 골랐는지 반환하는 함수
def mcq_task_generation(model, tokenizer, args, choices, prompt_with_context, prompt_without_context, device):
    tokenized_inputs = tokenizer(prompt_with_context, return_tensors="pt", truncation=True, max_length=args.max_seq_length)
    input_ids = tokenized_inputs["input_ids"].to(device)
    attention_mask = tokenized_inputs["attention_mask"].to(device)

    if not args.use_cad_decoding:    
        w_outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        w_logits = w_outputs.logits[:, -1, :]
        
        final_logits = w_logits

    final_prob = F.softmax(final_logits, dim=-1)
    pred_token_id_from_all = torch.argmax(final_prob, dim=-1).item()

    logits_of_options = []

    for choice_idx, choice in enumerate(choices):
        option = chr(ord('A')+choice_idx)
        if args.model_name == 'llama2-7b-chat':
            tokens = tokenizer.tokenize(option)
            option_id = tokenizer.convert_tokens_to_ids(tokens[0])
        elif args.model_name == 'llama3-Korean-Bllossom-8B':
            tokens = tokenizer.tokenize(" "+option)
            option_id = tokenizer.convert_tokens_to_ids(tokens[0])
        else:
            option_id = tokenizer.convert_tokens_to_ids(option)
        logits_of_options.append(final_logits[0][option_id])
    prob = F.softmax(torch.tensor(logits_of_options), dim=0)
    pred_idx_from_options = torch.argmax(prob, dim=-1)
    pred_label_from_options = chr(ord('A')+pred_idx_from_options)
    
    pred_label = pred_label_from_options
    
    return pred_label


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()

    # Basic parameters
    parser.add_argument("--data_path",
                        default=None,
                        type=str,
                        required=True,
                        help="The input data path. Should be .json file for the MLM task. ")
    parser.add_argument("--model_path",
                        default=None,
                        type=str,
                        required=True,
                        help="Path to pretrained model or model identifier from huggingface.co/models.")
    parser.add_argument("--output_dir",
                        default=None,
                        type=str,
                        required=True,
                        help="The output directory where the model predictions and checkpoints will be written.")
    parser.add_argument("--metric_dir",
                        default=None,
                        type=str,
                        required=True,
                        help="The output directory where the implementation metrics will be written.")
    parser.add_argument("--dataset_name",
                        type=str,
                        default=None,
                        help="Dataset name as output prefix to indentify each running of experiment.")
    parser.add_argument("--model_name",
                        default=None,
                        type=str,
                        help="Model name as output prefix to indentify each running of experiment.")
    parser.add_argument("--gold_neuron_file",
                        type=str,
                        required=True,
                        help="Golden neuron information file")
    parser.add_argument("--negative_neuron_file",
                        type=str,
                        required=True,
                        help="Negative neuron information file")
    
    # Other parameters
    parser.add_argument("--max_seq_length",
                        default=128,
                        type=int,
                        help="The maximum total input sequence length after WordPiece tokenization. \n"
                            "Sequences longer than this will be truncated, and sequences shorter \n"
                            "than this will be padded.")
    parser.add_argument("--no_cuda",
                        default=False,
                        action='store_true',
                        help="Whether not to use CUDA when available")
    parser.add_argument("--gpu_id",
                        type=str,
                        default='0',
                        help="available gpu_id id")
    parser.add_argument('--seed',
                        type=int,
                        default=42,
                        help="random seed for initialization")
    parser.add_argument("--gold_enhance_cn_num",
                        default=16,
                        type=int,
                        help="The number of context-aware neurons to be erased")
    parser.add_argument("--negative_enhance_cn_num",
                        default=6,
                        type=int,
                        help="The number of context-aware neurons to be erased")
    parser.add_argument("--enhance_strength_golden",
                        type=float,
                        required=True,
                        help="골든 뉴런에 강화 배수")
    parser.add_argument("--enhance_strength_negative",
                        type=float,
                        required=True,
                        help="네거티브 뉴런에 억제 배수)")
    parser.add_argument("--do_random_cn",
                        default=False,
                        action='store_true',
                        help="Set this flag if you want to randomly select context-aware neurons to operate on")
    parser.add_argument("--use_cad_decoding",
                        default=False,
                        action='store_true',
                        help="Set this flag if you want to use CAD decoding.")
    parser.add_argument("--use_instruction_prompt",
                        default=False,
                        action='store_true',
                        help="Set this flag if you want to use instruction prompt.")
    parser.add_argument("--instruction_prompt_type",
                        type=str)
    
    args = parser.parse_args()

    # set device
    if args.no_cuda or not torch.cuda.is_available():
        device = torch.device("cpu")
        n_gpu = 0
    elif len(args.gpu_id) == 1:
        device = torch.device("cuda:%s" % args.gpu_id)
        n_gpu = 1
    else:
        # !!! to implement multi-gpus
        pass
    logger.info("device: {} n_gpu: {}, distributed training: {}".format(device, n_gpu, bool(n_gpu > 1)))

    # set random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if n_gpu > 0:
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.metric_dir, exist_ok=True)

    # prepare eval set
    data = []
    with open(args.data_path, "r", encoding="utf-8") as fin:
        for line in fin:
            if line.strip():
                data.append(json.loads(line))

    # ========================== load model and tokenizer ===============================
    cache_dir = "/data"
    config = AutoConfig.from_pretrained(args.model_path, cache_dir=cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, cache_dir=cache_dir)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        low_cpu_mem_usage=True,
        device_map="auto",
        cache_dir=cache_dir,
        use_cache=False
    )

    if "llama" in args.model_name:
        print("删除了add_special_tokens")
        # tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        # model.resize_token_embeddings(len(tokenizer))

    model.eval()

    # logger.info("***** CUDA.empty_cache() *****")
    # torch.cuda.empty_cache()

    print(f'evaluating {args.model_name} with {args.dataset_name}...')
    if args.use_cad_decoding:
        print('Using CAD decoding...')
    
    print(f'evaluating {args.model_name} with {args.dataset_name}...')

# ================= 1) 조작 전(기록 기반) =================
    print("[BASELINE] using memory_result from dataset ...")
    # ------------------------------------------------------------
    before_states = states_from_memory(data)
    before_acc = acc_from_states(before_states)
    print(f"[BASELINE] total={before_acc['total']}, "
      f"correct={before_acc['correct']} ({before_acc['correct_acc']:.4f}), "
      f"wrong={before_acc['wrong']} ({before_acc['wrong_acc']:.4f}), "
      f"etc={before_acc['etc']} ({before_acc['etc_acc']:.4f})")


    # ================= 2) 뉴런 조작 =================
    if args.enhance_strength_negative != 1.0:
        print(f'[ENHANCE] applying neuron scaling ...')
        model, cns = enhance_neurons(args=args, model=model)
    else:
        cns = None

    # ================= 3) 조작 후 평가 =================
    print("[ENHANCED] evaluating after neuron enhancement ...")
    after_states, after_acc, predictions = run_eval(model, tokenizer, args, data, device)
    print(f"[ENHANCED] total={after_acc['total']}, "
      f"correct={after_acc['correct']} ({after_acc['correct_acc']:.4f}), "
      f"wrong={after_acc['wrong']} ({after_acc['wrong_acc']:.4f}), "
      f"etc={after_acc['etc']} ({after_acc['etc_acc']:.4f})")


    # ================= 4) 상태 전이 매트릭스 =================
    counts, ratios, pretty = compute_transition_matrix(before_states, after_states)

    # 보기 좋게 프린트
    print("\n[TRANSITION COUNTS] (rows=before, cols=after)")
    print("             ->  correct   wrong     etc")
    lab = ["correct","wrong","etc"]
    for i, row in enumerate(counts):
        print(f"{lab[i]:>8}     {row[0]:8d} {row[1]:8d} {row[2]:8d}")

    print("\n[TRANSITION RATIOS] (row-normalized)")
    print("             ->  correct    wrong      etc")
    for i, row in enumerate(ratios):
        print(f"{lab[i]:>8}     {row[0]:8.3f} {row[1]:8.3f} {row[2]:8.3f}")

    # ================= 5) 저장 =================
    file_out_path = os.path.join(args.metric_dir, f"{args.dataset_name}-{args.model_name}-all-metrics.jsonl")

    metrics_json = {
        "golden_enhanced cn num": args.gold_enhance_cn_num,
        "negative_enhanced cn num": args.negative_enhance_cn_num,
        "golden_enhance strength": args.enhance_strength_golden,
        "negative enhance strength": args.enhance_strength_negative,
        "baseline": {
            "correct": before_acc["correct"],
            "wrong": before_acc["wrong"],
            "etc": before_acc["etc"],
            "correct_acc": round(before_acc["correct_acc"] * 100, 2),
            "wrong_acc":   round(before_acc["wrong_acc"]   * 100, 2),
            "etc_acc":     round(before_acc["etc_acc"]     * 100, 2),
        },
        "enhanced": {
            "correct": after_acc["correct"],
            "wrong": after_acc["wrong"],
            "etc": after_acc["etc"],
            "correct_acc": round(after_acc["correct_acc"] * 100, 2),
            "wrong_acc":   round(after_acc["wrong_acc"]   * 100, 2),
            "etc_acc":     round(after_acc["etc_acc"]     * 100, 2),
        },
        "transitions": pretty,   # counts/ratios 함께 저장
        "changed cns": cns,
    }

    os.makedirs(args.metric_dir, exist_ok=True)
    with open(file_out_path, 'a', encoding='utf-8') as fout:
        fout.write(json.dumps(metrics_json, ensure_ascii=False) + "\n")
    print(f"\nSaved metric results in {file_out_path}.")
        
if __name__ == "__main__":
    main()