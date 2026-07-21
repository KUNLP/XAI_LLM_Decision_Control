export HF_HOME=/data
gpu_id=$1

model_path=meta-llama/Llama-2-7b-chat-hf # 수정 필요
model_name=llama2-7b-chat # 수정 필요


# test IRCAN
enhance_cn_num=change_this_to_the_optimal_parameter_from_validation
enhance_strength=change_this_to_the_optimal_parameter_from_validation

echo "Evaluating enhanced $model_name, where enhance_cn_num=${enhance_cn_num} enhance_strength=${enhance_strength}"
python src/3_enhance_and_evaluate.py \
    --model_path $model_path \
    --data_path data/KRE/COSE/cose_test.json \  #수정 필요
    --model_name $model_name \
    --dataset_name COSE \      # 수정 필요
    --cn_dir results/cn \      # 수정 필요
    --output_dir eval_results/test_results/COSE/outputs \    # 수정 필요
    --metric_dir eval_results/test_results/COSE/metrics \    # 수정 필요
    --gpu_id $gpu_id \
    --max_seq_length 512 \
    --enhance_cn_num ${enhance_cn_num} \
    --enhance_strength ${enhance_strength}