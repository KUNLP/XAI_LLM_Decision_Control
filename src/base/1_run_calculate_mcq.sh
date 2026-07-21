export HF_HOME=/data
python src/1_calculate_attribution_mcq.py \
    --model_path MLP-KTLim/llama-3-Korean-Bllossom-8B \       # 수정 필요
    --data_path data/Bllossom_KoConQA.jsonl \   # 수정 필요
    --model_name llama3-Korean-Bllossom-8B \
    --dataset_name Bllossom_KoConQA \    # 수정 필요
    --output_dir /data/\      # 수정 필요
    --gpu_id 1 \
    --max_seq_length 512 \
    --batch_size 5 \
    --batch_size_per_inference 1 \
    --seed 42