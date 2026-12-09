# QwenConnector for FLARE 2025

QwenConnector adapts Qwen2.5-VL-7B for the FLARE 2025 2D medical multimodal question-answering benchmark. The connector averages hidden states from two groups of 16 vision blocks, combines them with the final vision embeddings, and projects the result into the language model's input space.

## Setup

The pinned dependencies target Linux with an NVIDIA CUDA GPU. Use Python 3.11 and run the following commands from the repository root.

```bash
git clone https://github.com/plnguyen2908/QwenConnector.git
cd QwenConnector
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Dataset

Accept the access conditions on Hugging Face and download the public validation split. Keep the original directory structure under `original_data/validation-public/`. [FLARE-MLLM-2D dataset](https://huggingface.co/datasets/FLARE-MedFM/FLARE-MLLM-2D)

```text
original_data/
└── validation-public/
    └── <modality>/
        └── <dataset>/
            ├── <questions>.json
            └── imagesVal/
                └── <image>.jpg
```

Each annotation file contains a JSON array. Inference reads `TaskType`, `Question`, and `ImageName` from each record. `ImageName` can be a path or a list of paths relative to the annotation file. Public validation annotations also contain `Answer` for scoring.

## Run inference

The example uses the published connector checkpoint and the FLARE LoRA adapter. The script loads the connector model in 8-bit and uses the Qwen2.5-VL-7B-Instruct processor by default. [Connector checkpoint](https://huggingface.co/plnguyen2908/ConnectorQwenVL2_5) · [FLARE LoRA adapter](https://huggingface.co/plnguyen2908/qwen_connector_flare_lora)

```bash
CUDA_VISIBLE_DEVICES=0 python inference.py \
  --model_id plnguyen2908/ConnectorQwenVL2_5 \
  --checkpoint_path plnguyen2908/qwen_connector_flare_lora \
  --base_dataset_path original_data \
  --validation_type validation-public \
  --output_dir results \
  --output_filename predictions.json
```

The script writes `results/predictions.json` with the predicted answer in each record's `Answer` field. `--checkpoint_path` also accepts a local PEFT adapter directory. For other splits, set `--validation_type` to `validation-hidden` or `test` and use the corresponding directory name.

## Score public validation predictions

```bash
CUDA_VISIBLE_DEVICES=0 python eval.py \
  --base_dataset_path original_data \
  --prediction_file results/predictions.json \
  --output_dir results \
  --output_filename metrics.json
```

The evaluator matches predictions to public validation annotations by `ImageName` and `Question`, then writes per-task metrics and example counts to `results/metrics.json`. Report-generation scoring loads a separate model. [GREEN-RadLlama2-7B](https://huggingface.co/StanfordAIMI/GREEN-RadLlama2-7b)

To score the predictions shipped with the repository, set `--prediction_file predictions_8bit.json`. The repository also contains a saved [metrics file](metrics.json) and [model comparison figure](assets/model_performace_comparison.png).

## Training and deployment

- [`pretrain_connector.py`](pretrain_connector.py) trains the connector and supports LoRA. It expects a Hugging Face dataset saved to `<processed_data_dir>/train` with an `image` field and a `conversations` field containing `from` and `value` entries. The final save expects an initialized distributed process group.
- [`evaluate_model.py`](evaluate_model.py) evaluates model checkpoints on a prepared Hugging Face dataset saved to `<processed_data_dir>/validation`. Use `eval.py` to score prediction JSON from the raw FLARE split.
- [`run_pipeline.sh`](run_pipeline.sh) references `validate_dataset.py`, `prepare_data.py`, and `finetune_qwenvl.py`, which are missing from this checkout.
- The [Docker build](docker_deployment/Dockerfile) needs changes before it can run. The download step cannot import `vlm_arch` because the build does not copy it before running `download_models.py`. Container inference also imports `model.vlm_arch`, which the image does not include.

## License

The repository code is licensed under [Apache 2.0](LICENSE).
