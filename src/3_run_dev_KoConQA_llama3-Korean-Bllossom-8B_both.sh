export HF_HOME=/data
gpu_id=$1

model_path=MLP-KTLim/llama-3-Korean-Bllossom-8B
model_name=llama3-Korean-Bllossom-8B
data_path="data/Bllossom_KoConQA.jsonl"
dataset_name="Bllossom_KoConQA"
output_dir="final_result/0823/outputs"
metric_dir="final_result/0823/metrics"
gold_neuron_file="results/top_neurons/Q_Q+N_A_neurons_top20.json"
negative_neuron_file="results/top_neurons/Q_Q+N_NA_neurons_top20.json"

# 일반 실험
for enhance_cn_num in {4..16}
do
    # for enhance_strength_golden in 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9
    for enhance_strength_golden in 4 7 10 15 
    do
        # for enhance_strength_negative in 4 7 10 15
        for enhance_strength_negative in 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9
        do
            echo "Evaluating $model_name with $dataset_name, enhance_cn_num=${enhance  cn_num}, golden=${enhance_strength_golden}, negative=${enhance_strength_negative}"
            python src/3_enhance_and_evaluate_q_n_g.py \
                --model_path $model_path \
                --data_path $data_path \
                --model_name $model_name \
                --dataset_name $dataset_name \
                --gold_neuron_file $gold_neuron_file \
                --negative_neuron_file $negative_neuron_file \
                --output_dir $output_dir \
                --metric_dir $metric_dir \
                --gpu_id $gpu_id \
                --max_seq_length 512 \
                --enhance_cn_num ${enhance_cn_num} \
                --enhance_strength_golden ${enhance_strength_golden} \
                --enhance_strength_negative ${enhance_strength_negative}
        done
    done
done