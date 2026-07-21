import torch
import json
import random
import os

def enhance_neurons(args, model):
    
    with open(args.gold_neuron_file, "r", encoding="utf-8") as f:
        golden_list = json.load(f)  # list of [l,p,score,freq]

    with open(args.negative_neuron_file, "r", encoding="utf-8") as f:
        negative_list = json.load(f)  # list of [l,p,score,freq]

    # 2) (layer, pos)만 뽑기 (score/freq는 무시)
    golden_neurons = [(int(l), int(p)) for l, p, *_ in golden_list]
    negative_neurons = [(int(l), int(p)) for l, p, *_ in negative_list]
    
    # 골든 뉴런 가중치 조정
    for layer, pos in golden_neurons[:args.gold_enhance_cn_num]: 
        print(f"layer: {layer}, pos: {pos}")
        with torch.no_grad():
            print(f"before: {model.model.layers[layer].mlp.down_proj.weight[:, pos]}")
            model.model.layers[layer].mlp.down_proj.weight[:, pos] *= args.enhance_strength_golden
            print(f"after: {model.model.layers[layer].mlp.down_proj.weight[:, pos]}")
    
    # 네거티브 뉴런 가중치 조정
    for layer, pos in negative_neurons[:args.negative_enhance_cn_num]: 
        print(f"layer: {layer}, pos: {pos}")
        with torch.no_grad():
            print(f"before: {model.model.layers[layer].mlp.down_proj.weight[:, pos]}")
            model.model.layers[layer].mlp.down_proj.weight[:, pos] *= args.enhance_strength_negative
            print(f"after: {model.model.layers[layer].mlp.down_proj.weight[:, pos]}")
    return model, {
        "golden_only": golden_neurons[:args.gold_enhance_cn_num],
        "negative_only": negative_neurons[:args.negative_enhance_cn_num],
    }
