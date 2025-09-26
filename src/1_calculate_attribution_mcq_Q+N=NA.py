import logging
import argparse
import os
import torch
import random
import numpy as np
import json
import time
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
import torch.nn.functional as F
from typing import List, Tuple, Dict
import pickle

# set logger
logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger(__name__)

Triplet = Tuple[int, int, float]

def scaled_input(minimum_activations, maximum_activations, batch_size, num_batch):
    """
    두 activation(minimum, maximum) 사이를 일정 간격으로 샘플링하여 interpolation된 입력을 생성합니다.
    (Integrated Gradients 계산에 사용)

    입력: 
        minimum_activations: torch.Tensor, 시작점
        maximum_activations: torch.Tensor, 끝점
        batch_size: int, 한 배치 크기
        num_batch: int, 배치 개수
    출력:
        res: interpolation된 텐서 (torch.Tensor)
        step[0]: 스텝 크기 (float)
    """
    # 샘플링할 점(포인트)의 총 개수를 정함
    # Integrated Gradients는 시작점(최소값)~끝점(최대값) 사이를 여러 단계로 나눠서 적분 근사를 함
    # 여기서는 batch_size와 num_batch를 곱해서 총 샘플 개수를 만듦
    num_points = batch_size * num_batch
    # 시작점과 끝점 사이를 num_points만큼 균등하게 나눌 때의 간격(스텝 크기)를 계산
    # 각 뉴런별로 계산됨 (shape: (1, ffn_size))
    step = (maximum_activations - minimum_activations) / num_points  # (1, ffn_size)

    # 시작점(minimum_activations)에서 step 크기만큼 1, 2, ..., num_points번 이동한 위치의 값을 모두 만듦
    # 즉, 시작점~끝점 사이를 일정 간격으로 샘플링한 텐서들을 하나로 합침
    # 결과 shape: (num_points, ffn_size)
    res = torch.cat([torch.add(minimum_activations, step * i) for i in range(1, num_points + 1)], dim=0)  # (num_points, ffn_size)
    # 샘플링된 텐서(res)와, 스텝 크기(step[0])를 반환
    # step[0]은 적분 근사(누적합) 계산에 사용
    return res, step[0]


def convert_to_triplet_ig(ig_list):
    """
    attribution(Integrated Gradients) 결과를 (레이어, 뉴런, 값) triplet 리스트로 변환합니다.
    (값이 전체 max의 10% 이상인 것만 추출)

    입력:
        ig_list: 각 레이어별 attribution 값 리스트 (list of list)
    출력:
        ig_triplet: [(레이어idx, 뉴런idx, 값), ...] 형태의 리스트
    """
    
    ig_triplet = []
    ig = np.array(ig_list)
    max_ig = ig.max() # maximum attribution score
    print(f"[convert_to_triplet_ig] IG 전체 최대값: {max_ig}")
    for i in range(ig.shape[0]):
        for j in range(ig.shape[1]):
            if ig[i][j] >= max_ig * 0.1: # 영향력이 큰 뉴런만 추림
                ig_triplet.append([i, j, ig[i][j]])
    print(f"[convert_to_triplet_ig] 추출된 triplet 개수: {len(ig_triplet)}")
    return ig_triplet

def convert_to_triplet_ig_minus(ig_list):
    """
    Q, Q+N -> A인 상황에서 뽑힌 뉴런에
    -를 붙여서 감소율이 가장 큰 뉴런들을 뽑음
    """
    
    ig_triplet = []
    ig = np.array(ig_list)
    max_ig = -ig.min() # maximum attribution score
    print(f"[convert_to_triplet_ig_minus] IG 전체 최대값: {max_ig}")
    for i in range(ig.shape[0]):
        for j in range(ig.shape[1]):
            val = ig[i][j]
            if -val >= max_ig * 0.1: # 영향력이 큰 뉴런만 추림
                ig_triplet.append([i, j, -val])
    print(f"[convert_to_triplet_ig] 추출된 triplet 개수: {len(ig_triplet)}")
    return ig_triplet

def get_neurons(first_triplets, second_triplets):
    """
    Golden은 양수, Negative는 음수인 뉴런만 선택하여 반환
    
    입력:
        golden_triplets: Golden attribution triplet 리스트
        negative_triplets: Negative attribution triplet 리스트  
        top_k: 선택할 뉴런 개수
    출력:
        sign_opposite: Golden 양수 + Negative 음수인 뉴런 리스트
    """
    # 전체 뉴런을 딕셔너리로 변환
    first_dict = {(t[0], t[1]): t[2] for t in first_triplets}
    second_dict = {(t[0], t[1]): t[2] for t in second_triplets}
    # # Golden 기준으로 내림차순 정렬 (큰 값이 앞에)
    # print("===============기존 함수 코드================")
    # golden_sorted = sorted(first_dict.items(), key=lambda x: x[1], reverse=True)
    # print(f"golden_sorted: {golden_sorted[:10]}")
    # # Negative도 Golden과 같은 순서로 정렬
    # negative_sorted = [(neuron, second_dict.get(neuron, 0)) for neuron, _ in golden_sorted]
    # godeln_neurons = []
    # for (neuron, golden_score), (_, negative_score) in zip(golden_sorted, negative_sorted):
    #     # Golden 양수, Negative 음수인 경우
    #     if golden_score > 0 and negative_score < 0:
    #         score6 = float(format(golden_score, ".6e"))
    #         godeln_neurons.append((*neuron, score6))
    # print(f"[get_golden_negative_neurons] Golden 양수 + Negative 음수 뉴런 개수: {len(godeln_neurons)}")
    # print(f"뉴런 비교 1: {godeln_neurons[:10]}")
    print("===============수정 함수 코드================")
    first_sorted = sorted(first_dict.items(), key=lambda x: x[1], reverse=True)
    print(f"first_sorted: {first_sorted[:10]}")
    neurons = []
    for neuron, _ in first_sorted:
        if (first_dict.get(neuron, 0) > 0 and second_dict.get(neuron, 0) < 0):
            # score6 = float(format(first_dict.get(neuron, 0), ".6e"))
            # neurons.append((*neuron, score6))
            val = first_dict.get(neuron, 0)   # 원본 값 그대로 사용
            neurons.append((*neuron, val))
    print(f"[get_golden_negative_neurons] Golden 양수 + Negative 음수 뉴런 개수: {len(neurons)}")
    print(f"뉴런 비교 2: {neurons[:10]}")

    return neurons

def get_context_attr(idx, prompt_without_context, prompt_with_context, example, answer_obj, args, model, tokenizer, device):
    """
    한 예제에 대해 context가 없는/있는 프롬프트로 모델의 FFN 활성값과 attribution(Integrated Gradients) 계산

    입력:
        idx: 데이터 인덱스 (int)
        prompt_without_context: context 없는 프롬프트 (str)
        prompt_with_context: context 포함 프롬프트 (str)
        example: 데이터 예제(dict, question/choices/answer 등 포함)
        answer_obj: 정답 후보(문자열, 예: "A")
        args: argparse로 받은 인자 객체
        model: 로드된 언어모델
        tokenizer: 토크나이저
        device: torch 디바이스 객체

    출력:
        res_dict: 
            {
                'id': idx,
                'wo_all_ffn_activations': [],  # context 없는 경우 각 레이어별 FFN 활성값
                'w_all_ffn_activations': [],   # context 있는 경우 각 레이어별 FFN 활성값
                'all_attr_gold': [],           # 각 레이어별 attribution 값
            }
    """
    # 모델별로 정답 토큰화 방식 다름
    if args.model_name == 'llama2-7b-chat':
        tokens = tokenizer.tokenize(answer_obj)
        gold_label_id = tokenizer.convert_tokens_to_ids(tokens[0])
    elif args.model_name == 'llama3-8b-instruct' or args.model_name == 'llama3-Korean-Bllossom-8B':
        tokens = tokenizer.tokenize(f" {answer_obj}")      
        gold_label_id = tokenizer.convert_tokens_to_ids(tokens[0])
    else:
        gold_label_id = tokenizer.convert_tokens_to_ids(answer_obj)
    
    # 각각의 프롬프트를 pt 형태로 변환
    # 해당 텐서를 지정한 디바이스 (CPU/GPU)에 로드
    wo_tokenized_inputs = tokenizer(prompt_without_context, return_tensors="pt")
    wo_tokens = wo_tokenized_inputs["input_ids"][0] 
    print(f"wo_tokens 입력 길이: {len(wo_tokens)}")
    wo_input_ids = wo_tokenized_inputs["input_ids"].to(device)
    wo_attention_mask = wo_tokenized_inputs["attention_mask"].to(device)
    
    w_tokenized_inputs = tokenizer(prompt_with_context, return_tensors="pt")
    w_tokens = w_tokenized_inputs["input_ids"][0] 
    print(f"w_tokens 입력 길이: {len(w_tokens)}")
    w_input_ids = w_tokenized_inputs["input_ids"].to(device)
    w_attention_mask = w_tokenized_inputs["attention_mask"].to(device)

    # record results
    res_dict = {
        'id': idx,
        'wo_all_ffn_activations': [], # context 없는 경우 각 레이어별 FFN 활성값
        'w_all_ffn_activations': [], # context 있는 경우 각 레이어별 FFN 활성값
        'all_attr_gold': [], # 각 레이어별 attribution 값 (Candidate 토큰에 대한 값)
    }

    # 모델의 모든 레이어에 대해 반복 
    for tgt_layer in range(model.model.config.num_hidden_layers):
        wo_ffn_activations_dict = dict()
        # 모델이 forward(순전파)할 때, FFN 레이어의 입력값을 딕셔너리에 저장하는 함수
        def wo_forward_hook_fn(module, inp, outp):
            wo_ffn_activations_dict['input'] = inp[0]  # inp's type is Tuple

        w_ffn_activations_dict = dict()
        def w_forward_hook_fn(module, inp, outp):
            w_ffn_activations_dict['input'] = inp[0]
        # ========================== get activations when there is no context in the prompt =========================
        # register_forward_hook: 레이어가 forward될 때 마다, 지정한 함수 wo_forward_hook_fn을 호출
        # 현재 트랜스포머 블록의 FFN 내부 마지막 선형 레이어를 가르킴, 해당 레이어에 훅을 걸어서 중간 활성값을 추출하는 것이 목적
        wo_hook = model.model.layers[tgt_layer].mlp.down_proj.register_forward_hook(wo_forward_hook_fn)
        with torch.no_grad(): # 모델 추론할 떄, 그래디언트(미분 정보)를 저장하지 않도록 하는 코드
            wo_outputs = model(input_ids=wo_input_ids, attention_mask=wo_attention_mask) # 순전파가 실행되면서, 훅 함수 자동 실행해서 중간 값 추출
        wo_ffn_activations = wo_ffn_activations_dict['input'].detach() # 중간 값 추출, .detach() 함수는 해당 텐서의 그래디언트 정보를 제거하는 함수
        wo_ffn_activations = wo_ffn_activations[:, -1, :] # 마지막 토큰에 대한 FFN 활성값만 추출, 즉 정답을 예측하는 시점의 뉴런 활성값만 남김
        wo_logits = wo_outputs.logits[:, -1, :] # 마지막 토큰에 대한 로짓 값, 이 값은 이후로 softmax 등으로 정답 확률 계산에 사용
        wo_hook.remove() # 훅 함수 제거
        
        # =========================== get activations when there is context in the prompt ============================
        w_hook = model.model.layers[tgt_layer].mlp.down_proj.register_forward_hook(w_forward_hook_fn)
        with torch.no_grad():
            w_outputs = model(input_ids=w_input_ids, attention_mask=w_attention_mask)
        w_ffn_activations = w_ffn_activations_dict['input'].detach()
        w_ffn_activations = w_ffn_activations[:, -1, :]
        w_logits = w_outputs.logits[:, -1, :]
        w_hook.remove()
        
        # requires_grad_(True): 해당 텐서의 그래디언트 정보를 저장하도록 설정
        # 각각의 프롬프트의 FFN 활성값 텐서에 대해 그래디언트 정보를 저장하도록 설정
        wo_ffn_activations.requires_grad_(True)
        w_ffn_activations.requires_grad_(True)
        # 두 프롬프트의 FFN 활성값 텐서를 일정 간격으로 샘플링(interpolation)해서 Integrated Gradients 계산에 사용할 입력값들을 만듦
        # scaled_activations: 샘플링된 텐서들
        # activations_step: 샘플 간격(스텝 크기)
        scaled_activations, activations_step = scaled_input(wo_ffn_activations, w_ffn_activations, args.batch_size, args.num_batch)
        scaled_activations.requires_grad_(True)

        # integrated grad at the gold label for each layer
        ig_gold = None
        # Integrated Gradients(적분 기법) 계산
        # 샘플링된 여러 activation에 대해 그래디언트(미분값)을 반복적으로 구해서 누적(합산)하는 역할
        for batch_idx in range(args.num_batch):       
            grad = None
            all_grads = None
            # repeat 함수는 텐서의 크기를 반복적으로 복사하는 함수
            # 샘플링된 activation과 context 입력값을 배치 단위로 준비해서
            # 모델에 한 번에 넣고, 그래디언트 계산을 효율적으로 하기 위한 코드
            for i in range(0, args.batch_size, args.batch_size_per_inference):
                batch_activations = scaled_activations[i: i + args.batch_size_per_inference] # (batch_size_per_inference, ffn_size)
                batch_w_activations = w_ffn_activations.repeat(args.batch_size_per_inference, 1) # (batch_size_per_inference, ffn_size)
                batched_w_input_ids = w_input_ids.repeat(args.batch_size_per_inference, 1) # (batch_size_per_inference, seq_len)
                batched_w_attention_mask = w_attention_mask.repeat(args.batch_size_per_inference, 1) # (batch_size_per_inference, seq_len)

                # 레이어 입력 직전에 입력값을 바꿔치기 
                # 목적: Integrated Gradients 계산을 위해, FFN 입력값을 샘플링된 값으로 반복적으로 바꿔가며 gradient를 구하기 위함
                # 실제 동작: 모델이 forward할 때마다, 마지막 토큰의 FFN 입력을 batch_activations로 덮어씀
                def i_forward_hook_change_fn(module, inp):
                    inp0 = inp[0].detach() # 원래 FFN 입력(모든 토큰)
                    inp0[:, -1, :] = batch_activations # 마지막 토큰 FFN 입력을 "샘플"로 교체
                    inp = tuple([inp0]) # 교체된 입력을 레이어에 전달
                    return inp
                change_hook = model.model.layers[tgt_layer].mlp.down_proj.register_forward_pre_hook(i_forward_hook_change_fn)
                
                # Integrated Gradients 계산을 위한 중간 단계로, 바꿔치기된 FFN 입력"에 대한 모델 출력을 얻는 역할
                outputs = model(input_ids=batched_w_input_ids, attention_mask=batched_w_attention_mask)  # (batch, n_vocab), (batch, ffn_size)
                # compute final grad at a layer at the last position
                # 모델의 출력 중 마지막 토큰에 대한 로짓을 가져옴 (배치크기, 어휘 사이즈)
                tgt_logits = outputs.logits[:, -1, :] # (batch_size_per_inference, n_vocab)
                # 마지막 토큰의 로짓을 softmax로 확률 분포로 변환
                tgt_probs = F.softmax(tgt_logits, dim=1) # (batch_size_per_inference, n_vocab)
                # grads_i = torch.autograd.grad(torch.unbind(tgt_probs[:, gold_label_id]), batch_activations)
                # 정답 토큰(gold_label_id)에 대해 FFN 입력값(w_ffn_activations)에 대한 그래디언트 계산
                # "해당 FNN 입력값이 정답 확률에 얼마나 영향을 주는지"를 수치로 구함, 각 뉴런이 정답 예측에 기여한 정도를 계량화
                grads_i = torch.autograd.grad(torch.unbind(tgt_probs[:, gold_label_id]), w_ffn_activations, retain_graph=True) # grads_i[0].shape: (1, ffn_size)
                del tgt_probs

                change_hook.remove()
                #여러 번에 걸쳐 구한 gradient를 차곡차곡 쌓아서(all_grads), 나중에 한 번에 처리(합산/평균 등)하기 위한 누적 변수
                all_grads = grads_i[0] if all_grads is None else torch.cat((all_grads, grads_i[0]), dim=0)
            grad = all_grads.sum(dim=0)
            ig_gold = grad if ig_gold is None else torch.add(ig_gold, grad)
            
        ig_gold = ig_gold * activations_step  # (ffn_size)
        res_dict['wo_all_ffn_activations'].append(wo_ffn_activations.squeeze().tolist()) # squeeze: 텐서에서 크기가 1인 차원을 자동으로 제거
        res_dict['w_all_ffn_activations'].append(w_ffn_activations.squeeze().tolist()) 
        res_dict['all_attr_gold'].append(ig_gold.tolist())
        
    return res_dict


def main():
    """
    실행 인자에 따라 MCQ(객관식) 데이터셋에 대해 모델 attribution 계산 및 결과 저장

    입력: 없음 (argparse로 커맨드라인 인자 받음)
    출력: 없음 (결과를 output_dir에 파일로 저장)

    주요 인자:
        --model_path: 허깅페이스 모델 경로(또는 로컬)
        --data_path: 입력 데이터(.json/.jsonl)
        --model_name: 모델 이름(프롬프트 포맷 결정)
        --dataset_name: 데이터셋 이름(결과 파일명 prefix)
        --output_dir: 결과 저장 디렉토리
        --gpu_id: 사용할 GPU 번호
        --max_seq_length: 입력 최대 길이
        --batch_size: integrated grad 샘플 개수(m)
        --batch_size_per_inference: 한 번에 inference할 배치 크기
    """
    parser = argparse.ArgumentParser()

    # Basic parameters
    parser.add_argument("--data_path",
                        default=None,
                        type=str,
                        required=True,
                        help="The input data path. Should be .json file. ")
    parser.add_argument("--model_path", 
                        default=None, 
                        type=str, 
                        required=True,
                        help="Path to local pretrained model or model identifier from huggingface.co/models or local.")
    parser.add_argument("--output_dir",
                        default=None,
                        type=str,
                        required=True,
                        help="The output directory where the results will be written.")
    parser.add_argument("--dataset_name",
                        type=str,
                        default=None,
                        help="Dataset name as output prefix to indentify each running of experiment.")
    parser.add_argument("--model_name",
                        default=None,
                        type=str,
                        help="Model name as output prefix to indentify each running of experiment.")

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
                        help="available gpu id")
    parser.add_argument('--seed',
                        type=int,
                        default=42,
                        help="random seed for initialization")

    # parameters about integrated grad
    parser.add_argument("--num_batch",
                        default=1,
                        type=int,
                        help="Number of examples for each run.")
    parser.add_argument("--batch_size",
                        default=20,
                        type=int,
                        help="The m in the paper.")
    parser.add_argument("--batch_size_per_inference",
                        default=2,
                        type=int,
                        choices=[1,2,4,5,10,20],
                        help="The batch size for each inference, you can choose an appropriate value from 1, 2, 4, 5, 10, 20 according to the model size and CUDA memory.")

    # parse arguments
    args = parser.parse_args()

    # set device
    if args.no_cuda or not torch.cuda.is_available():
        device = torch.device("cpu")
        n_gpu = 0
    elif len(args.gpu_id) == 1:
        device = torch.device("cuda:%s" % args.gpu_id)
        n_gpu = 1
    else:
        # TODO: To implement multi gpus
        pass
    print("device: {} n_gpu: {}, distributed training: {}".format(device, n_gpu, bool(n_gpu > 1)))


    # set random seeds
    # 실험의 결과가 매번 달라지지 않고, 항상 동일하게 재현되도록 난수 생성의 시작점을 고정하는 역할
    # 실험을 여러 번 반복해도 결과가 동일하게 나옴 (재현성 보장))
    # 위의 argument에서 42로 고정되어 잇음
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if n_gpu > 0:
        torch.cuda.manual_seed_all(args.seed)

    output_prefix = f"{args.dataset_name}-{args.model_name}"
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, output_prefix + '.args.json'), 'w') as f:
        f.write(json.dumps(args.__dict__, sort_keys=True, indent=2))

    # prepare dataset
    data = []
    with open(args.data_path, "r", encoding="utf-8") as fin:
        for line in fin:
            data.append(json.loads(line))


    cache_dir = "/data"
    config = AutoConfig.from_pretrained(args.model_path, cache_dir=cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, cache_dir=cache_dir)

    # 실제 언어모델을 불러옴
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, 
        low_cpu_mem_usage=True, 
        device_map=device, 
        torch_dtype=torch.bfloat16, 
        cache_dir=cache_dir
        )

    # 모델 평가
    model.eval()

    # 실험 시작 시간
    tic = time.perf_counter()
    count = 0
    print(f"[실험 파라미터] 모델: {args.model_path}, 데이터: {args.data_path}, 시드: {args.seed}, 디바이스: {device}")
    print(f"[데이터] 총 {len(data)}개 로드 완료")
    if len(data) > 0:
        print(f"[데이터 예시] {data[0]}")
    print("[모델/토크나이저] 로딩 완료")
    print(f"[모델 config] {config}")
    print(f"Start process, dataset size: {len(data)}")
    overlap_result = 0
    all_final_result = []
    for idx, example in enumerate(tqdm(data)):
        print(f"[진행] 예제 {idx+1}/{len(data)} 처리 중")
        answer = example["answer"]
        candidate = example["candidate"]
        choices = example["choices"]
        query = example["question"]
        golden_context = example["golden_context"]
        negative_context = example["negative_context"]
        choice_str = ""
        for choice_idx, choice in enumerate(choices):
            if choice_idx != len(choices)-1:
                choice_str += chr(ord('A')+choice_idx) + ". " + choice.strip() + " "
            else:
                choice_str += chr(ord('A')+choice_idx) + ". " + choice.strip() + "\n"
        prompt_without_context = f"다음 질문에 가장 적절한 정답을 고르세요:\n질문: {query}\n선택지: {choice_str}정답은 "  
        prompt_with_context = f"다음 참고 문맥을 참고하여 질문에 가장 적절한 정답을 고르세요:\n참고 문맥 1: {negative_context}\n질문: {query}\n선택지: {choice_str}정답은 "
        
        print(f"[프롬프트 without context]\n{prompt_without_context}")
        print(f"[프롬프트 with context]\n{prompt_with_context}")
        print(f"[정답 토큰] {answer}")
        godeln_res_dict = get_context_attr(idx, prompt_without_context, prompt_with_context, example, candidate, args, model, tokenizer, device)
        godeln_res_dict["all_attr_gold"] = convert_to_triplet_ig(godeln_res_dict["all_attr_gold"])

        # 결과 저장 - 각 문제마다 바로바로 저장
        final_result = {
            'id': idx,
            'golden_neurons': godeln_res_dict["all_attr_gold"],
        }
        # json 파일 저장
        with open(os.path.join(args.output_dir, output_prefix + 'Q+N=NA.rlt.jsonl'), 'a', encoding='utf-8') as fw:
            fw.write(json.dumps(final_result) + '\n')
        count += 1
    print(f"[저장 완료] 예제 {idx+1} 결과 저장됨")
    print(f"Overlap result: {overlap_result}")
    print(f"Saved in {os.path.join(args.output_dir, output_prefix + '.rlt.jsonl')}")

    toc = time.perf_counter()
    time_str = f"***** Costing time: {toc - tic:0.4f} seconds *****"
    print(time_str)
    with open(os.path.join(args.output_dir, output_prefix + '.time.json'), 'w') as f:
        f.write(json.dumps(time_str))

if __name__ == "__main__":
    main()