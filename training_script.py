import torch
import time
import numpy as np
import pandas as pd
import os
import json
from datasets import load_dataset
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    Trainer, TrainingArguments, DataCollatorWithPadding,
    EarlyStoppingCallback
)
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_score, recall_score

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

RESULTS_FILE = "./results/model_results.csv"

def setup_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memory Available: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        torch.backends.cudnn.benchmark = True
    else:
        print("   No GPU available, using CPU instead")
    return device

model_names = [
    "distilbert-base-uncased",
    "bert-base-uncased",
    "roberta-base",
    "xlnet-base-cased", 
    "albert-base-v2",
    "electra-small-discriminator",
    "mobilebert-uncased", 
    "electra-base-discriminator",
    "bert-base-cased",
    "distilroberta-base",
    "mpnet-base",
    "all-MiniLM-L6-v2",
    "electra-small-generator",
    "roberta-base-squad2",
    "camembert-base"
]



def preprocess_function(examples, tokenizer):
    return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=128)

def compute_metrics(pred):
    preds = np.argmax(pred.predictions, axis=1)
    labels = pred.label_ids
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="weighted"),
        "precision": precision_score(labels, preds, average="weighted"),
        "recall": recall_score(labels, preds, average="weighted"),
    }

def save_results(model_name, train_time, accuracy, f1, precision, recall, model_size, report_dict):
    results_dir = os.path.dirname(RESULTS_FILE)
    os.makedirs(results_dir, exist_ok=True)

    results = {
        'model_name': model_name,
        'train_time_seconds': train_time,
        'accuracy': accuracy,
        'f1_score': f1,
        'precision': precision,
        'recall': recall,
        'model_size_parameters': model_size,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'detailed_report': json.dumps(report_dict)
    }

    df = pd.DataFrame([results])
    if os.path.exists(RESULTS_FILE):
        df.to_csv(RESULTS_FILE, mode='a', header=False, index=False)
    else:
        df.to_csv(RESULTS_FILE, index=False)
    
    print(f"Results saved to {RESULTS_FILE}")

def train_model(model_name, device, dataset, label_names, num_labels):
    print(f"\n🔧 Training model: {model_name}\n{'-'*50}")
    start_time = time.time()
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
        model = model.to(device)
        
        model_size = sum(p.numel() for p in model.parameters())
        print(f"Model size: {model_size:,} parameters")

        tokenized_dataset = dataset.map(lambda x: preprocess_function(x, tokenizer), batched=True)
        tokenized_dataset = tokenized_dataset.rename_column("label", "labels")
        tokenized_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
        
        output_dir = f"./results/{model_name.replace('/', '_')}"
        batch_size = 8 if "t5" in model_name.lower() else 16
        
        training_args = TrainingArguments(
            output_dir=output_dir,
            evaluation_strategy="steps",
            save_strategy="steps",
            save_steps=500,
            eval_steps=500,
            save_total_limit=1,
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            learning_rate=2e-5,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            num_train_epochs=3,
            weight_decay=0.01,
            logging_dir=f"{output_dir}/logs",
            logging_steps=100,
            report_to="none",
            fp16=torch.cuda.is_available() and not ("t5" in model_name.lower()), 
            gradient_accumulation_steps=2,
            dataloader_num_workers=0, 
            dataloader_pin_memory=torch.cuda.is_available()
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_dataset["train"],
            eval_dataset=tokenized_dataset["validation"],
            tokenizer=tokenizer,
            data_collator=DataCollatorWithPadding(tokenizer),
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
        )

        trainer.train()
        train_time = time.time() - start_time
        test_output = trainer.predict(tokenized_dataset["test"])

        preds = np.argmax(test_output.predictions, axis=1)
        overall_f1 = f1_score(test_output.label_ids, preds, average="weighted")
        overall_accuracy = accuracy_score(test_output.label_ids, preds)
        overall_precision = precision_score(test_output.label_ids, preds, average="weighted")
        overall_recall = recall_score(test_output.label_ids, preds, average="weighted")

        print(f"Training Time: {train_time:.2f} seconds")
        print(f"Overall Accuracy: {overall_accuracy:.4f}")
        print(f"Overall Weighted F1 Score: {overall_f1:.4f}\n")

        report = classification_report(test_output.label_ids, preds, target_names=label_names, zero_division=0, output_dict=True)
        print("F1 Score per Emotion Category:\n")
        print(classification_report(test_output.label_ids, preds, target_names=label_names, zero_division=0))

        save_results(
            model_name, 
            train_time, 
            overall_accuracy, 
            overall_f1, 
            overall_precision, 
            overall_recall,
            model_size,
            report
        )
        
    except Exception as e:
        print(f"Error during training {model_name}: {str(e)}")
        error_results = {
            'model_name': model_name,
            'error': str(e),
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        print(f"Error logged for {model_name}")
        raise  

if __name__ == '__main__':
    device = setup_device()
    
    dataset = load_dataset("dair-ai/emotion")
    label_names = dataset["train"].features["label"].names
    num_labels = len(label_names)

    for model_name in model_names:
        try:
            train_model(model_name, device, dataset, label_names, num_labels)
        except Exception as e:
            print(f"Error training {model_name}: {str(e)}")
            continue
