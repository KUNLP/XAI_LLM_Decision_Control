export HF_HOME=/data
python src/1_calculate_attribution_mcq_Q+N=NA.py \
    --model_path MLP-KTLim/llama-3-Korean-Bllossom-8B \
    --data_path data/Bllossom_KoConQA.jsonl \
    --model_name llama3-Korean-Bllossom-8B \
    --dataset_name Bllossom_KoConQA \
    --output_dir /data/sbpark110542/hclt/neuron_data/model_Q+Q_N \
    --gpu_id 1 \
    --max_seq_length 512 \
    --batch_size 5 \
    --batch_size_per_inference 1 \
    --seed 42