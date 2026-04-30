"""Evaluation script for multi-modal dialogue system."""

import os
import json
import logging
from typing import Dict, Any, Optional
import torch
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.utils.config import Config
from src.utils.utils import set_seed, get_device, setup_logging
from src.data.dataset import create_data_loaders
from src.models.model import create_model
from src.eval.metrics import DialogueEvaluator, evaluate_model
from transformers import AutoTokenizer


class Evaluator:
    """Comprehensive evaluator for multi-modal dialogue system."""
    
    def __init__(self, config: Config):
        """Initialize evaluator.
        
        Args:
            config: Evaluation configuration.
        """
        self.config = config
        self.device = get_device(config.model.device)
        
        # Setup logging
        setup_logging(config.log_level)
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.model = None
        self.tokenizer = None
        self.dataloaders = None
        self.evaluator = None
        
    def setup(self) -> None:
        """Setup evaluation components."""
        self.logger.info("Setting up evaluation components...")
        
        # Create data loaders
        self.dataloaders, self.data_processor = create_data_loaders(self.config)
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model.text_model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Create model
        self.model = create_model(self.config)
        
        # Load checkpoint
        checkpoint_path = "checkpoints/best_model.pt"
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.logger.info("Loaded trained model from checkpoint")
        else:
            self.logger.warning("No trained model found. Using pre-trained weights.")
        
        self.model.to(self.device)
        self.model.eval()
        
        # Create evaluator
        self.evaluator = DialogueEvaluator(self.config)
        
        self.logger.info("Evaluation setup complete!")
    
    def evaluate_split(self, split: str) -> Dict[str, float]:
        """Evaluate model on a specific split.
        
        Args:
            split: Data split to evaluate ("train", "val", "test").
            
        Returns:
            Dictionary with evaluation metrics.
        """
        if split not in self.dataloaders:
            raise ValueError(f"Split {split} not found in dataloaders")
        
        self.logger.info(f"Evaluating on {split} split...")
        
        # Evaluate
        metrics = evaluate_model(
            self.model,
            self.dataloaders[split],
            self.tokenizer,
            self.config
        )
        
        return metrics
    
    def evaluate_all_splits(self) -> Dict[str, Dict[str, float]]:
        """Evaluate model on all splits.
        
        Returns:
            Dictionary with metrics for each split.
        """
        results = {}
        
        for split in ["train", "val", "test"]:
            if split in self.dataloaders:
                try:
                    results[split] = self.evaluate_split(split)
                    self.logger.info(f"Completed evaluation on {split} split")
                except Exception as e:
                    self.logger.error(f"Failed to evaluate {split} split: {e}")
                    results[split] = {}
        
        return results
    
    def create_detailed_report(self, results: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
        """Create detailed evaluation report.
        
        Args:
            results: Evaluation results for all splits.
            
        Returns:
            Detailed report with analysis.
        """
        report = {
            "summary": {},
            "detailed_metrics": results,
            "analysis": {},
            "recommendations": []
        }
        
        # Summary statistics
        all_metrics = set()
        for split_results in results.values():
            all_metrics.update(split_results.keys())
        
        for metric in all_metrics:
            values = []
            for split, split_results in results.items():
                if metric in split_results:
                    values.append(split_results[metric])
            
            if values:
                report["summary"][metric] = {
                    "mean": np.mean(values),
                    "std": np.std(values),
                    "min": np.min(values),
                    "max": np.max(values)
                }
        
        # Analysis
        if "test" in results:
            test_metrics = results["test"]
            
            # BLEU analysis
            if "bleu" in test_metrics:
                bleu_score = test_metrics["bleu"]
                if bleu_score > 0.3:
                    report["analysis"]["bleu"] = "Good BLEU score, model generates fluent responses"
                elif bleu_score > 0.1:
                    report["analysis"]["bleu"] = "Moderate BLEU score, room for improvement"
                else:
                    report["analysis"]["bleu"] = "Low BLEU score, consider training improvements"
            
            # ROUGE analysis
            if "rouge1" in test_metrics:
                rouge_score = test_metrics["rouge1"]
                if rouge_score > 0.4:
                    report["analysis"]["rouge"] = "Good ROUGE score, good content overlap"
                elif rouge_score > 0.2:
                    report["analysis"]["rouge"] = "Moderate ROUGE score"
                else:
                    report["analysis"]["rouge"] = "Low ROUGE score, improve content relevance"
            
            # Perplexity analysis
            if "perplexity" in test_metrics:
                perplexity = test_metrics["perplexity"]
                if perplexity < 10:
                    report["analysis"]["perplexity"] = "Low perplexity, model is confident"
                elif perplexity < 50:
                    report["analysis"]["perplexity"] = "Moderate perplexity"
                else:
                    report["analysis"]["perplexity"] = "High perplexity, model is uncertain"
        
        # Recommendations
        if "test" in results:
            test_metrics = results["test"]
            
            if test_metrics.get("bleu", 0) < 0.2:
                report["recommendations"].append("Improve response fluency - consider longer training or better data")
            
            if test_metrics.get("rouge1", 0) < 0.3:
                report["recommendations"].append("Improve content relevance - check data quality and model architecture")
            
            if test_metrics.get("perplexity", 100) > 20:
                report["recommendations"].append("Reduce model uncertainty - consider regularization or more training data")
            
            if test_metrics.get("accuracy", 0) < 0.1:
                report["recommendations"].append("Improve exact match accuracy - focus on response consistency")
        
        return report
    
    def save_results(self, results: Dict[str, Any], output_dir: str = "assets") -> None:
        """Save evaluation results.
        
        Args:
            results: Evaluation results.
            output_dir: Output directory.
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Save detailed results
        results_path = os.path.join(output_dir, "evaluation_results.json")
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)
        
        # Save summary CSV
        if "detailed_metrics" in results:
            summary_data = []
            for split, metrics in results["detailed_metrics"].items():
                row = {"split": split}
                row.update(metrics)
                summary_data.append(row)
            
            df = pd.DataFrame(summary_data)
            csv_path = os.path.join(output_dir, "evaluation_summary.csv")
            df.to_csv(csv_path, index=False)
        
        self.logger.info(f"Results saved to {output_dir}")
    
    def print_results(self, results: Dict[str, Any]) -> None:
        """Print evaluation results.
        
        Args:
            results: Evaluation results.
        """
        print("\n" + "="*60)
        print("EVALUATION RESULTS")
        print("="*60)
        
        # Print summary
        if "summary" in results:
            print("\nSUMMARY METRICS:")
            print("-" * 30)
            for metric, stats in results["summary"].items():
                print(f"{metric:15s}: {stats['mean']:.4f} ± {stats['std']:.4f}")
        
        # Print detailed results
        if "detailed_metrics" in results:
            print("\nDETAILED RESULTS:")
            print("-" * 30)
            for split, metrics in results["detailed_metrics"].items():
                print(f"\n{split.upper()} SPLIT:")
                for metric, value in metrics.items():
                    print(f"  {metric:15s}: {value:.4f}")
        
        # Print analysis
        if "analysis" in results and results["analysis"]:
            print("\nANALYSIS:")
            print("-" * 30)
            for metric, analysis in results["analysis"].items():
                print(f"{metric:15s}: {analysis}")
        
        # Print recommendations
        if "recommendations" in results and results["recommendations"]:
            print("\nRECOMMENDATIONS:")
            print("-" * 30)
            for i, rec in enumerate(results["recommendations"], 1):
                print(f"{i}. {rec}")
        
        print("\n" + "="*60)


def main():
    """Main evaluation function."""
    # Load configuration
    config = Config()
    
    # Set seed
    set_seed(config.seed)
    
    # Create evaluator
    evaluator = Evaluator(config)
    
    # Setup and evaluate
    evaluator.setup()
    
    # Evaluate all splits
    results = evaluator.evaluate_all_splits()
    
    # Create detailed report
    report = evaluator.create_detailed_report(results)
    
    # Print results
    evaluator.print_results(report)
    
    # Save results
    evaluator.save_results(report)
    
    print("\nEvaluation completed!")


if __name__ == "__main__":
    main()
