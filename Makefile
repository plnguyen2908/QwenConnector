alignment:
	accelerate launch pretrain_connector.py \
    --model_name_or_path FreedomIntelligence/HuatuoGPT-Vision-7B-Qwen2.5VL \
    --processed_data_dir processed_data_tuning \
    --output_dir qwen_alignment \
    --num_epochs 1 \
	--freeze_vision_tower \
	--freeze_multi_modal_projector \
	--freeze_language_model \
	--learning_rate 2e-3 \
	--batch_size 1 \
	--gradient_accumulation_steps 64 \
	--run_name alignment \
	--save_steps 100

instruction_tuning:
	accelerate launch pretrain_connector.py \
    --model_name_or_path qwen_alignment/final \
    --processed_data_dir processed_data_instruction_tuning \
    --output_dir instruction_tuning \
    --num_epochs 1 \
	--freeze_vision_tower \
	--freeze_multi_modal_projector \
	--freeze_language_model \
	--learning_rate 2e-4 \
	--batch_size 1 \
	--gradient_accumulation_steps 64 \
	--run_name alignment \
	--save_steps 500  \
	--use_lora \
	--lora_rank 32 \
	--lora_alpha 64

flare_tuning:
	accelerate launch finetune_qwenvl.py \
    --model_name_or_path final_tuning_weight \
    --processed_data_dir processed_data_qwenvl \
    --output_dir flare_tuning_connector \
    --num_epochs 3 \
	--freeze_vision_tower \
	--freeze_multi_modal_projector \
	--freeze_language_model \
	--learning_rate 2e-4 \
	--batch_size 1 \
	--gradient_accumulation_steps 16 \
	--run_name flare_tuning \
	--lora_rank 32 \
	--lora_alpha 64

evaluate:
	python evaluate_model.py \
	--model_name_or_path final_tuning_weight \
	--lora_weights flare_tuning/checkpoint-2000 \
	--output_dir evaluation_results/ours-2000 \
	--skip_base_model \
	--eval_batch_size 2

inference:
	CUDA_VISIBLE_DEVICES=2 python inference.py \
	--model_id plnguyen2908/ConnectorQwenVL2_5 \
	--checkpoint_path plnguyen2908/qwen_connector_flare_lora \
	--base_dataset_path original_data \
	--validation_type validation-public \
	--output_filename predictions_8bit_public.json

inference:
	CUDA_VISIBLE_DEVICES=4 python inference.py \
	--model_id Qwen/Qwen2.5-VL-7B-Instruct \
	--checkpoint_path leoyinn/flare25-qwen2.5vl \
	--base_dataset_path original_data \
	--validation_type validation-hidden \
	--output_filename predictions_qwen_hidden.json

CUDA_VISIBLE_DEVICES=6 python inference.py \
	--model_id FreedomIntelligence/HuatuoGPT-Vision-7B-Qwen2.5VL \
	--checkpoint_path finetuned_qwenvl_huatuo/checkpoint-4000 \
	--base_dataset_path original_data \
	--validation_type validation-public \
	--output_filename predictions_huatuo_4bit_public.json

# to_evaluate: predictions.json, predictions_4000.json, predictions_4000_8bit_16gb.json, predictions_4000_4bit.json

CUDA_VISIBLE_DEVICES=2 torchrun --rdzv_endpoint=localhost:29300  eval.py --base_dataset_path original_data --prediction_file predictions_4000_4bit_public.json