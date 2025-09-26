import json
import orjson
from collections import defaultdict
from typing import Dict, Tuple, List
from tqdm import tqdm
import numpy as np
import time
import itertools
Triplet = Tuple[int, int, float]  # (layer, pos, score)

def load_neurons(file_path: str, cut_percent: float = 10.0) -> Dict[Tuple[int, int], Tuple[float, int]]:
    """
    JSONL 파일을 읽어 모든 데이터의 뉴런을 전역 집계.
    (layer, pos)를 key로 사용하여 빈도(freq)와 최고 점수(max score)를 저장.
    """
    print("load_neurons 수행중")
    # defaultdict은 초기값을 설정해주는 딕셔너리
    # 음수 무한대로 설정하여 아래의 max값 비교할 때, 초기값이 들어가지 않음 
    golden_neurons = defaultdict(lambda: [float('-inf'), 0])  # [max_score, freq]
    idx = 0
    with open(file_path, 'rb', buffering=8*1024*1024) as f:
        start_time = time.time()
        for line in f:
            print(f"데이터 처리: {idx}")
            record = orjson.loads(line)

            # golden_neurons 처리
            # golden_neurons (layer, pos) 끼리 가장 큰 값으로 저장
            if 'golden_neurons' in record:
                for layer, pos, score in record['golden_neurons']:
                    key = (layer, pos)
                    golden_neurons[key][0] = max(golden_neurons[key][0], score)
                    golden_neurons[key][1] += 1
            idx +=1
    golden_sorted = sorted(
    [(l, p, score, freq) for (l, p), (score, freq) in golden_neurons.items()],
    key=lambda x: (x[3], x[2]),  # freq → score 순
    reverse=True
)
    return golden_sorted

if __name__ == "__main__":
    # 현재 작업 디렉토리를 기준으로 한 상대 경로 사용
    golden_file_path = "/data/sbpark110542/hclt/neuron_data/model_Q+Q_N/Bllossom_KoConQA-llama3-Korean-Bllossom-8B_Q+N=A.rlt.jsonl"
    # golden_file_path = "/data/sbpark110542/hclt/neuron_data/model_Q+Q_N/Bllossom_KoConQA-llama3-Korean-Bllossom-8B_Q+N=NA.rlt.jsonl"
    golden_neurons = load_neurons(golden_file_path)
    print(f"Golden neurons: {len(golden_neurons)}개")

    with open("/home/sbpark110542/hclt/results/top_neurons/Q_Q+N_A_neurons.json", "w") as fn:
        json.dump(golden_neurons, fn, ensure_ascii=False, indent=2)
    # with open("/home/sbpark110542/hclt/results/top_neurons/Q_Q+N_NA_neurons.json", "w") as fn:
    #     json.dump(golden_neurons, fn, ensure_ascii=False, indent=2)