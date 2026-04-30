"""Evaluation metrics and utilities for multi-modal dialogue system."""

import torch
import numpy as np
from typing import Dict, List, Optional, Any, Union
import logging
from collections import defaultdict

# Evaluation metrics
try:
    from sacrebleu import BLEU
    from rouge_score import rouge_scorer
    from bert_score import score as bert_score
    import nltk
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    BLEU_AVAILABLE = True
except ImportError:
    BLEU_AVAILABLE = False
    logging.warning("Some evaluation metrics not available. Install sacrebleu, rouge-score, bert-score, nltk")

from ..utils.utils import get_device


class DialogueEvaluator:
    """Evaluator for multi-modal dialogue system."""
    
    def __init__(self, config):
        """Initialize evaluator.
        
        Args:
            config: Evaluation configuration.
        """
        self.config = config
        self.device = get_device()
        
        # Initialize metrics
        self.metrics = {}
        if BLEU_AVAILABLE:
            self.metrics["bleu"] = BLEU()
            self.metrics["rouge"] = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
            
            # Download NLTK data if needed
            try:
                nltk.data.find('tokenizers/punkt')
            except LookupError:
                nltk.download('punkt')
    
    def compute_perplexity(
        self, 
        model: torch.nn.Module, 
        dataloader: torch.utils.data.DataLoader
    ) -> float:
        """Compute perplexity on dataset.
        
        Args:
            model: Trained model.
            dataloader: Data loader.
            
        Returns:
            Perplexity score.
        """
        model.eval()
        total_loss = 0.0
        total_tokens = 0
        
        with torch.no_grad():
            for batch in dataloader:
                # Move to device
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # Forward pass
                outputs = model(
                    text_input_ids=batch["text_input_ids"],
                    text_attention_mask=batch["text_attention_mask"],
                    audio=batch["audio"],
                    images=batch["image"],
                    response_input_ids=batch["response_input_ids"],
                    response_attention_mask=batch["response_attention_mask"]
                )
                
                loss = outputs["loss"]
                total_loss += loss.item() * batch["response_input_ids"].size(0)
                total_tokens += batch["response_input_ids"].numel()
        
        avg_loss = total_loss / total_tokens
        perplexity = np.exp(avg_loss)
        
        return perplexity
    
    def compute_bleu(
        self, 
        predictions: List[str], 
        references: List[str]
    ) -> Dict[str, float]:
        """Compute BLEU scores.
        
        Args:
            predictions: List of predicted responses.
            references: List of reference responses.
            
        Returns:
            Dictionary with BLEU scores.
        """
        if not BLEU_AVAILABLE:
            return {"bleu": 0.0}
        
        try:
            # Tokenize
            pred_tokens = [pred.split() for pred in predictions]
            ref_tokens = [[ref.split()] for ref in references]
            
            # Compute BLEU scores
            bleu_scores = {}
            smoothing = SmoothingFunction().method1
            
            for n in [1, 2, 3, 4]:
                scores = []
                for pred, ref in zip(pred_tokens, ref_tokens):
                    score = sentence_bleu(ref, pred, weights=(1/n,) * n, smoothing_function=smoothing)
                    scores.append(score)
                bleu_scores[f"bleu_{n}"] = np.mean(scores)
            
            # Overall BLEU
            bleu_scores["bleu"] = bleu_scores["bleu_4"]
            
            return bleu_scores
            
        except Exception as e:
            logging.warning(f"BLEU computation failed: {e}")
            return {"bleu": 0.0}
    
    def compute_rouge(
        self, 
        predictions: List[str], 
        references: List[str]
    ) -> Dict[str, float]:
        """Compute ROUGE scores.
        
        Args:
            predictions: List of predicted responses.
            references: List of reference responses.
            
        Returns:
            Dictionary with ROUGE scores.
        """
        if not BLEU_AVAILABLE:
            return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
        
        try:
            rouge_scores = {"rouge1": [], "rouge2": [], "rougeL": []}
            
            for pred, ref in zip(predictions, references):
                scores = self.metrics["rouge"].score(ref, pred)
                rouge_scores["rouge1"].append(scores["rouge1"].fmeasure)
                rouge_scores["rouge2"].append(scores["rouge2"].fmeasure)
                rouge_scores["rougeL"].append(scores["rougeL"].fmeasure)
            
            # Average scores
            return {k: np.mean(v) for k, v in rouge_scores.items()}
            
        except Exception as e:
            logging.warning(f"ROUGE computation failed: {e}")
            return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    
    def compute_bert_score(
        self, 
        predictions: List[str], 
        references: List[str]
    ) -> Dict[str, float]:
        """Compute BERTScore.
        
        Args:
            predictions: List of predicted responses.
            references: List of reference responses.
            
        Returns:
            Dictionary with BERTScore metrics.
        """
        if not BLEU_AVAILABLE:
            return {"bert_score": 0.0}
        
        try:
            P, R, F1 = bert_score(predictions, references, lang="en", verbose=False)
            return {
                "bert_score_precision": P.mean().item(),
                "bert_score_recall": R.mean().item(),
                "bert_score_f1": F1.mean().item(),
                "bert_score": F1.mean().item()
            }
        except Exception as e:
            logging.warning(f"BERTScore computation failed: {e}")
            return {"bert_score": 0.0}
    
    def compute_accuracy(
        self, 
        predictions: List[str], 
        references: List[str]
    ) -> Dict[str, float]:
        """Compute exact match accuracy.
        
        Args:
            predictions: List of predicted responses.
            references: List of reference responses.
            
        Returns:
            Dictionary with accuracy metrics.
        """
        exact_matches = sum(1 for pred, ref in zip(predictions, references) if pred.strip() == ref.strip())
        accuracy = exact_matches / len(predictions) if predictions else 0.0
        
        return {"accuracy": accuracy}
    
    def compute_length_metrics(
        self, 
        predictions: List[str], 
        references: List[str]
    ) -> Dict[str, float]:
        """Compute length-based metrics.
        
        Args:
            predictions: List of predicted responses.
            references: List of reference responses.
            
        Returns:
            Dictionary with length metrics.
        """
        pred_lengths = [len(pred.split()) for pred in predictions]
        ref_lengths = [len(ref.split()) for ref in references]
        
        return {
            "avg_pred_length": np.mean(pred_lengths),
            "avg_ref_length": np.mean(ref_lengths),
            "length_ratio": np.mean(pred_lengths) / np.mean(ref_lengths) if np.mean(ref_lengths) > 0 else 0.0
        }
    
    def evaluate_model(
        self, 
        model: torch.nn.Module, 
        dataloader: torch.utils.data.DataLoader,
        tokenizer: Any
    ) -> Dict[str, float]:
        """Evaluate model on dataset.
        
        Args:
            model: Trained model.
            dataloader: Data loader.
            tokenizer: Text tokenizer.
            
        Returns:
            Dictionary with evaluation metrics.
        """
        model.eval()
        predictions = []
        references = []
        
        with torch.no_grad():
            for batch in dataloader:
                # Move to device
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # Generate responses
                outputs = model(
                    text_input_ids=batch["text_input_ids"],
                    text_attention_mask=batch["text_attention_mask"],
                    audio=batch["audio"],
                    images=batch["image"]
                )
                
                # Decode predictions
                pred_ids = outputs["generated_ids"]
                for ids in pred_ids:
                    pred_text = tokenizer.decode(ids, skip_special_tokens=True)
                    predictions.append(pred_text)
                
                # Get references
                ref_ids = batch["response_input_ids"]
                for ids in ref_ids:
                    ref_text = tokenizer.decode(ids, skip_special_tokens=True)
                    references.append(ref_text)
        
        # Compute metrics
        metrics = {}
        
        # BLEU scores
        metrics.update(self.compute_bleu(predictions, references))
        
        # ROUGE scores
        metrics.update(self.compute_rouge(predictions, references))
        
        # BERTScore
        metrics.update(self.compute_bert_score(predictions, references))
        
        # Accuracy
        metrics.update(self.compute_accuracy(predictions, references))
        
        # Length metrics
        metrics.update(self.compute_length_metrics(predictions, references))
        
        # Perplexity
        metrics["perplexity"] = self.compute_perplexity(model, dataloader)
        
        return metrics
    
    def create_leaderboard(
        self, 
        results: Dict[str, Dict[str, float]], 
        model_names: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Create evaluation leaderboard.
        
        Args:
            results: Dictionary with model results.
            model_names: List of model names.
            
        Returns:
            Formatted leaderboard.
        """
        if model_names is None:
            model_names = list(results.keys())
        
        leaderboard = {
            "models": model_names,
            "metrics": {},
            "rankings": {}
        }
        
        # Extract metrics
        all_metrics = set()
        for model_results in results.values():
            all_metrics.update(model_results.keys())
        
        # Compute rankings for each metric
        for metric in all_metrics:
            metric_values = []
            for model_name in model_names:
                if model_name in results and metric in results[model_name]:
                    metric_values.append((model_name, results[model_name][metric]))
                else:
                    metric_values.append((model_name, 0.0))
            
            # Sort by metric value (higher is better for most metrics)
            reverse = metric not in ["perplexity"]  # Lower perplexity is better
            metric_values.sort(key=lambda x: x[1], reverse=reverse)
            
            leaderboard["metrics"][metric] = {
                model_name: value for model_name, value in metric_values
            }
            leaderboard["rankings"][metric] = [
                model_name for model_name, _ in metric_values
            ]
        
        return leaderboard


def evaluate_model(
    model: torch.nn.Module, 
    dataloader: torch.utils.data.DataLoader,
    tokenizer: Any,
    config
) -> Dict[str, float]:
    """Evaluate model and return metrics.
    
    Args:
        model: Trained model.
        dataloader: Data loader.
        tokenizer: Text tokenizer.
        config: Evaluation configuration.
        
    Returns:
        Dictionary with evaluation metrics.
    """
    evaluator = DialogueEvaluator(config)
    return evaluator.evaluate_model(model, dataloader, tokenizer)
