import torch
import json
import random
import os

def enhance_neurons(args, model):
    
    with open(args.golden_neuron_file, "r", encoding="utf-8") as f:
        golden_list = json.load(f)  # list of [l,p,score,freq]

    # 2) (layer, pos)만 뽑기 (score/freq는 무시)
    golden_neurons = [(int(l), int(p)) for l, p, *_ in golden_list]
    print(f"golden_neurons: {golden_neurons}")
    # 네거티브 뉴런 강화
    print(f"golden_neurons:\n")

    for layer, pos in golden_neurons[:args.enhance_cn_num]: 
        print(f"layer: {layer}, pos: {pos}")
        with torch.no_grad():
            print(f"before: {model.model.layers[layer].mlp.down_proj.weight[:, pos]}")
            model.model.layers[layer].mlp.down_proj.weight[:, pos] *= args.enhance_strength_golden
            print(f"after: {model.model.layers[layer].mlp.down_proj.weight[:, pos]}")

    return model, {
        "golden_only": golden_neurons[:args.enhance_cn_num],
    }
