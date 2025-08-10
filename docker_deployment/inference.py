import os
import json
import argparse
import glob
import re
from PIL import Image
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoProcessor, Qwen2_5_VLForConditionalGeneration, GenerationConfig
from model.vlm_arch import ConnectorQwen2_5_VLForConditionalGeneration
from peft import PeftModel
import logging
import datetime

# torch.cuda.set_per_process_memory_fraction(0.3478, device=0)

# os.makedirs("logs", exist_ok=True)
# def setup_logging():
#     """Set up logging configuration"""
#     # Create logger
#     logger = logging.getLogger(__name__)
#     logger.setLevel(logging.INFO)
    
#     # Clear any existing handlers
#     logger.handlers.clear()
    
#     # Create formatters
#     formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    
#     # Console handler
#     console_handler = logging.StreamHandler()
#     console_handler.setLevel(logging.INFO)
#     console_handler.setFormatter(formatter)
#     logger.addHandler(console_handler)
    
#     return logger
# logger = setup_logging()
# ================================================================================
# ARGUMENT PARSING
# ================================================================================

def parse_args():
    """Parse command line arguments for prediction script."""
    parser = argparse.ArgumentParser(
        description="Qwen 2.5VL prediction script for medical image analysis",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Model Configuration
    model_group = parser.add_argument_group('Model Configuration')
    model_group.add_argument(
        "--model_id",
        type=str,
        default="plnguyen2908/med_qwen_connector_7b",
        help="HuggingFace model identifier for base PaliGemma2 model"
    )
    model_group.add_argument(
        "--processor_id",
        type=str,
        default="Qwen/Qwen2.5-VL-7B-Instruct",
        help="HuggingFace model identifier for base PaliGemma2 model"
    )
    
    # Data Configuration
    data_group = parser.add_argument_group('Data Configuration')
    data_group.add_argument(
        "--base_dataset_path", 
        type=str, 
        default="original_dataset",
        help="Base path to dataset directory (e.g., original_dataset)"
    )
    data_group.add_argument(
        "--output_dir",
        type=str,
        default = ".",
        help="Output directory for prediction results"
    )
    data_group.add_argument(
        "--output_filename",
        type=str,
        default="predictions.json",
        help="Filename for the output predictions file"
    )
    
    # Inference Configuration
    inference_group = parser.add_argument_group('Inference Configuration')
    inference_group.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="Maximum number of new tokens to generate"
    )
    inference_group.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Device to run inference on"
    )
    
    return parser.parse_args()


# ================================================================================
# UTILITY FUNCTIONS
# ================================================================================

def find_json_files(base_path):
    """Recursively find all JSON files in the specified directory."""
    json_files = []
    for root, dirs, files in os.walk(base_path):
        for file in files:
            if file.endswith('.json'):
                json_files.append(os.path.join(root, file))
    return json_files


def validate_paths(dataset_path):
    """Validate that required paths exist."""
    # Check dataset path
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset path does not exist: {dataset_path}")
    
    # Find JSON files
    json_files = find_json_files(dataset_path)
    if not json_files:
        raise FileNotFoundError(f"No JSON files found in {dataset_path}")
    
    return json_files


# ================================================================================
# ANSWER PARSING FUNCTIONS
# ================================================================================

def parse_answer(output, task_type):
    """Parse model output based on task type"""
    # Handle NaN task_type values
    if task_type is None or (hasattr(task_type, '__class__') and task_type.__class__.__name__ == 'float' and str(task_type) == 'nan'):
        # logger.warning(f"Invalid task_type: {task_type}, defaulting to 'classification'")
        task_type = "classification"
    
    # Ensure task_type is a string
    task_type = str(task_type)
    
    # Normalize task type for consistent parsing
    task_type_normalized = task_type.lower().strip().replace("_", " ").replace("-", " ")
    
    # Clean output first to remove chat template artifacts
    cleaned_output = output
    
    # Remove chat template artifacts
    if "assistant\n" in cleaned_output:
        cleaned_output = cleaned_output.rsplit("assistant\n", 1)[-1].strip()
    elif "assistant:" in cleaned_output.lower():
        idx = cleaned_output.lower().rfind("assistant:")
        cleaned_output = cleaned_output[idx + len("assistant:"):].strip()
    
    # Remove system/user markers
    for marker in ["system\n", "user\n"]:
        if cleaned_output.startswith(marker):
            cleaned_output = cleaned_output[len(marker):].strip()
    
    # Try to extract content after "Answer:" if present
    if "Answer:" in cleaned_output:
        cleaned_output = cleaned_output.rsplit("Answer:", 1)[-1].strip()
    
    if "classification" in task_type_normalized and "multi" not in task_type_normalized:
        # Classification (Disease Diagnosis) - extract single answer
        final_answer_str = cleaned_output.splitlines()
        if len(final_answer_str) >= 1:
            last_line = final_answer_str[-1].strip()
            return last_line
        return final_answer_str.strip()
        
        # Try to find a single letter A-E, possibly surrounded by common punctuation or short phrases.
        # match = re.search(r"\b([A-E])(?:[.\)\s]|$)", final_answer_str.upper())
        # if match:
        #     final_answer_str = match.group(1)
        # else:
        #     # If no clear A-E choice, take the last word as fallback
        #     words = final_answer_str.split()
        #     if words:
        #         final_answer_str = words[-1]
        
        # Final cleanup
        # final_answer_str = re.sub(r'^[\s\.,:\'\"]+|[\s\.,:\'\"]+$', '', final_answer_str)
        
        # logger.debug(f"Classification parsing: Raw: '{output}' -> Cleaned: '{cleaned_output}' -> Final: '{final_answer_str}'")
        # logger.info(cleaned_output)
    
    elif "multi" in task_type_normalized and "label" in task_type_normalized:
        # Multi-label classification - extract multiple labels
        try:
            answer_part = cleaned_output
            
            # Handle different separator formats based on dataset
            # Periapical dataset uses semicolon ";" 
            # ChestDR dataset uses comma ","
            labels = []
            
            # First try to extract from list format [label1, label2, ...]
            if "[" in answer_part and "]" in answer_part:
                match = re.search(r'\[([^\]]+)\]', answer_part)
                if match:
                    labels_str = match.group(1)
                    # Try semicolon first, then comma
                    if ";" in labels_str:
                        labels = [l.strip().strip("'\"") for l in labels_str.split(';') if l.strip()]
                        return '; '.join(labels)
                    elif ',' in labels_str:
                        labels = [l.strip().strip("'\"") for l in labels_str.split(',') if l.strip()]
                        return ', '.join(labels)
                    return labels_str.strip()
                
            # Handle direct label listing - try semicolon first (periapical), then comma (chestdr)
            if ";" in answer_part:
                labels = [l.strip() for l in answer_part.split(';') if l.strip()]
                return '; '.join(labels)
            elif "," in answer_part:
                # For comma separation, be more careful to avoid splitting within labels
                # Split by comma but rejoin if it looks like we split within a single label
                potential_labels = [l.strip() for l in answer_part.split(',') if l.strip()]
                labels = potential_labels
                return ', '.join(labels)
            else:
                # Single label or unrecognized format
                labels = [answer_part.strip()] if answer_part.strip() else ['']
            
            return str(labels[0])
            
        except Exception as e:
            # logger.warning(f"Failed to parse multi-label output: {output}. Error: {e}")
            return [cleaned_output.strip()]
    
    elif "instance" in task_type_normalized and "detection" in task_type_normalized:
        # Instance Detection - extract identity-mapped bounding boxes (e.g., chromosomes)
        try:
            # Instance detection expects JSON format: {"1": [[x,y,x,y], ...], "2": [[x,y,x,y]], ...}
            
            # Simple approach: just try to parse the JSON as-is
            if cleaned_output.startswith("{") and cleaned_output.endswith("}"):
                try:
                    json_data = json.loads(cleaned_output)
                    if isinstance(json_data, dict):
                        # Convert to standardized format: dict with string keys and list of [x,y,x,y] boxes
                        result = {}
                        for key, boxes in json_data.items():
                            if isinstance(boxes, list):
                                # Handle both single box and multiple boxes per chromosome
                                if len(boxes) > 0 and isinstance(boxes[0], list) and len(boxes[0]) == 4:
                                    # Multiple boxes: [[x,y,x,y], [x,y,x,y]]
                                    result[str(key)] = [[int(coord) for coord in box] for box in boxes]
                                elif len(boxes) == 4 and all(isinstance(x, (int, float)) for x in boxes):
                                    # Single box: [x,y,x,y]
                                    result[str(key)] = [[int(coord) for coord in boxes]]
                        return str(result)
                except json.JSONDecodeError as e:
                    # logger.warning(f"Failed to parse instance detection JSON: {e}")
            
            # If not valid JSON, return empty dict
            # logger.warning(f"Instance detection output not in expected JSON format: {cleaned_output[:100]}...")
                    return str({})
            return str({})
            
        except Exception as e:
            # logger.warning(f"Failed to parse instance detection output: {cleaned_output}. Error: {e}")
            return str({})
    
    elif "detection" in task_type_normalized:
        # Detection - extract bounding boxes
        try:
            # Handle JSON format detection references like:
            # {"1": [[x1,y1,w1,h1], [x2,y2,w2,h2]], "2": [[x3,y3,w3,h3]], ...}
            
            # First try to parse as JSON (for ground truth references)
            if cleaned_output.startswith("{") and cleaned_output.endswith("}"):
                try:
                    json_data = json.loads(cleaned_output)
                    if isinstance(json_data, dict):
                        # Extract all bounding boxes from all keys
                        all_boxes = []
                        for key, boxes in json_data.items():
                            if isinstance(boxes, list):
                                for box in boxes:
                                    if isinstance(box, list) and len(box) == 4:
                                        all_boxes.append([int(coord) for coord in box])
                        return str(all_boxes)
                except json.JSONDecodeError:
                    pass
            
            # Detection expects [x_min, y_min, x_max, y_max] format (same as instance detection)
            # Try the exact format: [[x_min, y_min, x_max, y_max], ...]
            bracket_pattern = r'\[\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]\s*\]'
            matches = re.findall(bracket_pattern, cleaned_output)
            if matches:
                return str([[int(x_min), int(y_min), int(x_max), int(y_max)] for x_min, y_min, x_max, y_max in matches])
            
            # Try to find any list of 4 numbers in [x_min, y_min, x_max, y_max] format
            number_pattern = r'\[?\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]?'
            matches = re.findall(number_pattern, cleaned_output)
            if matches:
                return str([[int(x_min), int(y_min), int(x_max), int(y_max)] for x_min, y_min, x_max, y_max in matches])
            
            return str([])
        except Exception as e:
            # logger.warning(f"Failed to parse detection output: {cleaned_output}. Error: {e}")
            return str([])
    
    elif "counting" in task_type_normalized:
        # Cell Counting - extract count number
        try:
            answer_part = cleaned_output
            
            # First, check if this looks like an incomplete instruction/explanation
            incomplete_indicators = [
                "to accurately count", "to provide an accurate count", "to count the cells",
                "we need to", "i would need to", "to determine", "to estimate",
                "follow these steps", "carefully examine", "inspect each"
            ]
            
            if any(indicator in answer_part.lower() for indicator in incomplete_indicators):
                # logger.debug(f"Detected incomplete counting response: {answer_part[:100]}...")
                return None
            
            # Look for explicit count statements first
            explicit_patterns = [
                r'count.*?(?:is|are|equals?|totals?)\s*:?\s*(\d+)',
                r'(?:total|number|count)\s*(?:is|are|equals?|of)?\s*:?\s*(\d+)',
                r'(\d+)\s*cells?\s*(?:visible|present|identified|counted)',
                r'approximately\s*(\d+)',
                r'estimated?\s*(\d+)'
            ]
            
            for pattern in explicit_patterns:
                matches = re.findall(pattern, answer_part.lower())
                if matches:
                    # Take the largest number if multiple matches (likely the actual count)
                    numbers = [int(m) for m in matches]
                    return str(max(numbers))
            
            # Only extract standalone numbers, avoid numbered lists
            # Look for numbers not preceded by step indicators
            number_pattern = r'(?<!step\s)(?<!\d\.\s)(?<!procedure\s)(\d+)(?!\.\s)'
            matches = re.findall(number_pattern, cleaned_output, re.IGNORECASE)
            
            if matches:
                # Convert to integers and filter out obvious outliers for cell counting
                numbers = []
                for match in matches:
                    num = int(match)
                    # Filter out obvious non-count numbers (like procedure steps 1-10)
                    if num > 10 or (num <= 10 and len(matches) == 1):  # Allow small numbers only if it's the only number
                        numbers.append(num)
                
                if numbers:
                    # For counting, usually the largest reasonable number is the count
                    return str(max(numbers))
            
            # Fallback: try to convert the whole cleaned output
            try:
                return str(int(float(cleaned_output)))
            except ValueError:
                pass
                
            return None  # Could not parse any count
            
        except (ValueError, IndexError) as e:
            # logger.warning(f"Failed to parse counting answer: '{cleaned_output}'. Error: {e}")
            return None
    
    elif "regression" in task_type_normalized:
        # Regression - extract numeric value (can be float)
        try:
            # Look for percentage values first (common in regression tasks)
            # logger.info(cleaned_output)
            percentage_pattern = r'(-?\d+\.?\d*)\s*%'
            matches = re.findall(percentage_pattern, cleaned_output)
            if matches:
                return str(float(matches[0]))
            
            # Look for any decimal number
            number_pattern = r'(-?\d+\.?\d*)'
            matches = re.findall(number_pattern, cleaned_output)
            if matches:
                return str(float(matches[0]))
            
            return str(float(cleaned_output))
        except (ValueError, IndexError) as e:
            # logger.warning(f"Failed to parse regression answer: '{cleaned_output}'. Error: {e}")
            return None
    
    elif "report" in task_type_normalized or "generation" in task_type_normalized:
        # Report Generation - return cleaned text
        return cleaned_output.strip()
    
    # Default case - return cleaned output
    return cleaned_output



# ================================================================================
# MODEL LOADING FUNCTIONS
# ================================================================================

def verify_offline_mode():
    """Verify that we're running in offline mode with local models only."""
    # Set offline environment variables
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    
    print("🔒 Offline mode enabled - no internet access required")
    print("📦 All models will be loaded from local files only")

def load_model_and_processor(model_id, processor_id, checkpoint_path, device="cuda:0"):
    # Enable offline mode first
    verify_offline_mode()

    models_dir = "/app/models"
    base_model_path = os.path.join(models_dir, 'ConnectorQwenVL')
    adapter_model_path = os.path.join(models_dir, 'flare25-ConnectorQwenVL')
    
    print(f"🔄 Loading models from local directories (offline mode)...")
    print(f"  Base model path: {base_model_path}")
    print(f"  Adapter path: {adapter_model_path}")

    quantization_config = BitsAndBytesConfig(
        load_in_8bit=True,
    )

    if not os.path.exists(base_model_path):
        raise FileNotFoundError(f"Base model not found at {base_model_path}. Models should be pre-downloaded during Docker build.")
    
    if not os.path.exists(adapter_model_path):
        raise FileNotFoundError(f"Adapter model not found at {adapter_model_path}. Models should be pre-downloaded during Docker build.")
    
    # Load base model
    print(f"Loading processor from: {base_model_path}")
    try:
        processor = AutoProcessor.from_pretrained(
            base_model_path,
            local_files_only=True,
            use_auth_token=False
        )
        print(f"Processor loaded successfully")
    except Exception as e:
        raise RuntimeError(f"Failed to load processor from local files: {e}")

    print(f"Loading tokenizer from: {base_model_path}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            base_model_path,
            local_files_only=True,
            use_auth_token=False
        )
        print(f"Tokenizer loaded successfully")
    except Exception as e:
        raise RuntimeError(f"Failed to load tokenizer from local files: {e}")

    print(f"Loading 8-bit quantized base model from: {base_model_path}")
    try:
        base_model = ConnectorQwen2_5_VLForConditionalGeneration.from_pretrained(
            base_model_path,
            quantization_config=quantization_config,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            local_files_only=True,
            use_auth_token=False
        )
        print(f"Base model loaded successfully")
    except Exception as e:
        raise RuntimeError(f"Failed to load base model from local files: {e}")
    
    print(f"Loading FLARE adapter from: {adapter_model_path}")
    try:
        model = PeftModel.from_pretrained(
            base_model,
            adapter_model_path,
            local_files_only=True,
            use_auth_token=False
        )
        print(f"FLARE adapter loaded successfully")
    except Exception as e:
        raise RuntimeError(f"Failed to load adapter from local files: {e}")
            
    # Ensure padding side is set to left for decoder-only models
    tokenizer.padding_side = 'left'
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token # Common practice for decoder-only
        # logger.info(f"Tokenizer pad_token not set. Using eos_token as pad_token: {tokenizer.pad_token}")

    print(f"Successfully loaded all models from local directories (offline mode)!")
    
    return model, processor, tokenizer


def create_evaluation_prompt(row, images):
    """Create evaluation prompt that matches training format but WITHOUT the answer"""
    # Handle NaN task_type values
    task_type_raw = row["TaskType"]
    if task_type_raw is None or (hasattr(task_type_raw, '__class__') and task_type_raw.__class__.__name__ == 'float' and str(task_type_raw) == 'nan'):
        # logger.warning(f"Invalid task_type: {task_type_raw}, defaulting to 'classification'")
        task_type_raw = "classification"
    
    # Same task type normalization as training
    task_type = str(task_type_raw).lower().strip().replace("_", " ").replace("-", " ")
    question = row['Question'].strip()
    
    # Same task-specific instructions as training
    if task_type == "classification":
        instruction = "Look at the image carefully and classify what you see. Provide a clear, specific answer."
    elif task_type == "multi label classification":
        instruction = "Examine the image and identify all relevant labels or categories that apply. List them clearly."
    elif task_type == "detection":
        instruction = "Examine the image and detect the specified objects or features. Be precise in your response."
    elif task_type == "instance detection":
        instruction = "Look at the image and identify specific instances of the target objects. Provide precise detection results."
    elif task_type == "counting":
        instruction = "Count the specified objects or features in the image. Provide an accurate numerical answer."
    elif task_type == "regression":
        instruction = "Analyze the image and provide a quantitative assessment. Give your answer with appropriate precision."
    elif task_type == "report generation":
        instruction = "Examine the medical image thoroughly and generate a report describing your findings."
    else:
        instruction = "Look at the image and answer the question accurately based on what you observe."
        # logger.warning(f"Unknown task type '{row['task_type']}' (normalized: '{task_type}') - using default instruction")
    
    # Create exact same format as training but stop at user message
    full_question = f"{instruction}\n\n{question}"
    
    # Create content array with all images following Qwen2.5-VL format
    content = []
    
    # Add all images to content
    for image_path in images:
        content.append({"type": "image", "image": image_path})
    
    # Add text question
    content.append({"type": "text", "text": full_question})
    
    return {
        "messages": [
            {
                "role": "user",
                "content": content
            }
        ]
    }

# ================================================================================
# PREDICTION FUNCTIONS
# ================================================================================

def predict_on_file(input_file, model, processor, tokenizer, max_new_tokens=1024, device="cuda:0"):
    """Perform predictions on a single JSON file containing questions and images."""
    IMAGE_TOKEN = "<image>"
    
    # Load data
    with open(input_file) as f:
        val_data = json.load(f)
    
    print(f"Processing {len(val_data)} samples from {os.path.basename(input_file)}")
    
    # Process each sample
    task_skipped_count = 0
    for sample in tqdm(val_data, desc=f"Predicting {os.path.basename(input_file)}"):
        # task_type = sample["TaskType"]
        # task_type_normalized = task_type.lower().strip().replace("_", " ").replace("-", " ")
        # if "classification" not in task_type_normalized:
        #     continue
        try:
            # Handle image loading
            img_field = sample["ImageName"]
            if isinstance(img_field, list):
                img_paths = img_field[:5]  # Limit to 10 images max
            else:
                img_paths = [img_field]
            
            # Load and validate images  
            imgs = []
            for img_path in img_paths:
                full_path = os.path.join(os.path.dirname(input_file), img_path)
                try:
                    img = Image.open(full_path).convert("RGB")
                    imgs.append(img)
                except Exception as e:
                    print(f"Warning: Failed to load image {img_path}: {e}")
                    continue
            
            if not imgs:
                print(f"Warning: No valid images for sample, skipping")
                sample["Answer"] = "Error: No valid images"
                continue
            
            # Prepare input
            prompt_data = create_evaluation_prompt(sample, img_paths)
            prompt_text = tokenizer.apply_chat_template(
                prompt_data["messages"],
                tokenize=False,
                add_generation_prompt=True
            )

            data_inputs = processor(
                    text=[prompt_text],
                    images=imgs if imgs else None,
                    return_tensors="pt",
                    padding=True,
                    truncation=True
                )

            for k, v in data_inputs.items():
                if torch.is_tensor(v):
                    data_inputs[k] = v.to(model.device)
            

            model.eval()
            
            # Generate prediction

            with torch.no_grad():
                generated_ids = model.generate(
                    input_ids=data_inputs["input_ids"],
                    attention_mask=data_inputs.get("attention_mask"),
                    pixel_values=data_inputs.get("pixel_values"),
                    image_grid_thw=data_inputs.get("image_grid_thw"),
                    max_new_tokens=max_new_tokens,
                    repetition_penalty=1.0,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                    do_sample=False
                )

                torch.cuda.empty_cache()

            if generated_ids is None:
                # logger.error(f"Model generation failed for a batch. Skipping one sample of {input_file}.")
                task_skipped_count += 1
                continue

            
            # Decode output
            output = processor.tokenizer.batch_decode(
                generated_ids, 
                skip_special_tokens=True
            )[0]
            
            # Parse answer based on task type
            parsed_answer = parse_answer(output, sample.get("TaskType", ""))
            sample["Answer"] = parsed_answer

            # logger.info(f"Sample: {sample}")
            
        except Exception as e:
            print(f"Error processing sample: {e}")
            sample["Answer"] = f"Error: {str(e)}"
    
    return val_data


# ================================================================================
# MAIN PROCESSING FUNCTION
# ================================================================================

def run_predictions(args):
    """
    Main function to run predictions on all JSON files in the dataset directory.
    
    Args:
        args: Parsed command line arguments
        
    Returns:
        int: Number of predictions made
    """
    # Construct full dataset path
    dataset_path = args.base_dataset_path
    
    # Validate paths and find JSON files
    print("Validating paths and discovering files...")
    input_files = validate_paths(dataset_path, args.checkpoint_path)
    
    print(f"Found {len(input_files)} JSON files in {dataset_path}:")
    for file in input_files:
        print(f"  - {os.path.relpath(file, dataset_path)}")
    
    # Load model and processor
    print("\nLoading model and processor...")
    model, processor, tokenizer = load_model_and_processor(
        args.model_id, 
        args.processor_id,
        None, 
        args.device
    )
    # Run predictions on all files
    print(f"\nRunning predictions...")
    all_predictions = []
    
    for input_file in input_files:
        predictions = predict_on_file(
            input_file, 
            model, 
            processor, 
            tokenizer,
            args.max_new_tokens,
            args.device
        )
        all_predictions.extend(predictions)
    
    # Save results
    print(f"\nSaving results...")
    output_dir = args.output_dir if args.output_dir else "."
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, args.output_filename)
    
    with open(output_file, "w") as f:
        json.dump(all_predictions, f, indent=2)
    
    return len(all_predictions)


# ================================================================================
# SCRIPT ENTRY POINT
# ================================================================================

if __name__ == "__main__":
    args = parse_args()
    
    print("Qwen 2.5VL Medical Image Prediction")
    print("=" * 50)
    print(f"Base dataset path: {args.base_dataset_path}")
    print(f"Base Model: plnguyen2908/med_qwen_connector_7b")
    print(f"Output directory: {args.output_dir}")
    print(f"Device: {args.device}")

    try:
        # logger.info(f"Starting evaluation for {args.model_id}")
        prediction_count = run_predictions(args)
        print(f"\nSuccessfully completed {prediction_count} predictions")
    except Exception as e:
        print(f"\nError: {e}")
        raise 