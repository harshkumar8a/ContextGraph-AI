import json
import time
import pandas as pd
from typing import Dict, List, Optional

# Import DeepEval components
from deepeval.metrics import (
    HallucinationMetric,
    FaithfulnessMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
)
from deepeval.test_case import LLMTestCase
from deepeval.models import OllamaModel  
from langsmith import traceable
# Import your RAG graph
from backend.graph.graph_builder import rag_graph
from backend.constants.constant import *
import os
from dotenv import load_dotenv
load_dotenv()



# 1. Load Gold Dataset 
def load_dataset(filepath: str) -> List[Dict]:
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            dataset = json.load(f)
        print(f"Successfully loaded {len(dataset)} test cases.")
        return dataset
    except FileNotFoundError:
        print(f"Error: Gold dataset file not found at {filepath}. Exiting.")
        return []
    except json.JSONDecodeError:
        print(f"Error: Could not parse JSON from {filepath}. Check its format. Exiting.")
        return []

# 2. Define Your Ollama Model (LLM-as-a-Judge) 
try:
    # Using a capable open-source model
    # Replace 'llama3.1' with your downloaded model name. 'mistral' is also a good choice.
    ollama_judge = OllamaModel(
        model= LLM_MODEL,               # Specify your Ollama model name
        base_url=BASE_URL, # Optional: Your Ollama server URL
        temperature=0.0                 # Use 0 for deterministic evaluation results
    )
    print(f"Initialized Ollama judge with model: {ollama_judge.get_model_name()}")
except Exception as e:
    print(f"CRITICAL ERROR initializing OllamaModel: {e}")
    print("Please ensure Ollama is running and the model is pulled (e.g., `ollama pull llama3.1`)")
    exit()

# --- 3. Configure Metrics ---
# Pass our ollama_judge instance to each metric.
hallucination_metric = HallucinationMetric(threshold=0.5, model=ollama_judge)
faithfulness_metric = FaithfulnessMetric(threshold=0.5, model=ollama_judge)
contextual_recall_metric = ContextualRecallMetric(threshold=0.5, model=ollama_judge)
contextual_relevancy_metric = ContextualRelevancyMetric(threshold=0.5, model=ollama_judge)

# 4. Define the Evaluation Function 
@traceable(name="RAG Evaluation with Ollama")
def evaluate_rag_system():
    dataset = load_dataset("backend/evaluation/gold_dataset.json")
    if not dataset:
        return

    results: List[Dict] = []

    for idx, item in enumerate(dataset, 1):
        question = item["question"]
        expected_answer = item["expected_answer"]

        print("\n" + "=" * 80)
        print(f"TEST CASE {idx}")
        print(f"❓ Question: {question[:100]}...") # Print truncated question

        # --- 5. Invoke RAG System & Track Latency ---
        start_time = time.time()
        response = rag_graph.invoke({"question": question})
        end_time = time.time()
        latency = round(end_time - start_time, 2)
        print(f"⚡ Latency: {latency}s")

        # 6. Extract Outputs 
        actual_answer = response.get("answer", "NO ANSWER GENERATED")
        # **IMPORTANT**: Adjust this line to how your graph returns context.
        # It might be response['documents'] or response['context']
        raw_context = response.get("context", [])
        retrieved_context = normalize_context(raw_context)

        # 7. Create Test Case 
        test_case = LLMTestCase(
            input=question,
            actual_output=actual_answer,
            expected_output=expected_answer,
            retrieval_context=retrieved_context,
            context=retrieved_context, # Some metrics might expect 'context'
        )

        # 8. Run Evaluations 
        # Each `measure` method returns the metric object which now contains a score.
        hallucination_metric.measure(test_case)
        faithfulness_metric.measure(test_case)
        contextual_recall_metric.measure(test_case)
        contextual_relevancy_metric.measure(test_case)

        # 9. Store Results 
        row = {
            "question": question,
            "expected_answer": expected_answer,
            "actual_answer": actual_answer,
            "retrieved_context": " | ".join(retrieved_context), # Simple string for CSV
            "latency": latency,
            "hallucination_score": hallucination_metric.score,
            "hallucination_success": hallucination_metric.is_successful(),
            "faithfulness_score": faithfulness_metric.score,
            "faithfulness_success": faithfulness_metric.is_successful(),
            "contextual_recall_score": contextual_recall_metric.score,
            "contextual_recall_success": contextual_recall_metric.is_successful(),
            "contextual_relevancy_score": contextual_relevancy_metric.score,
            "contextual_relevancy_success": contextual_relevancy_metric.is_successful(),
        }
        results.append(row)

        # Optional: Print a quick summary
        print(f"✅ Hallucination: {hallucination_metric.score:.2f} (Pass: {hallucination_metric.is_successful()})")

    # 10. Final Reporting & Export 
    if results:
        df = pd.DataFrame(results)
        # Calculate and print average scores
        print("\n" + "=" * 80)
        print("EVALUATION SUMMARY")
        print("=" * 80)
        avg_scores = df[['hallucination_score', 'faithfulness_score', 'contextual_recall_score', 'contextual_relevancy_score']].mean()
        print(f"Average Hallucination Score: {avg_scores['hallucination_score']:.2f} (Lower is better)")
        print(f"Average Faithfulness Score: {avg_scores['faithfulness_score']:.2f} (Higher is better)")
        # Save to CSV for detailed analysis
        csv_path = "evaluation_results.csv"
        df.to_csv(csv_path, index=False)
        print(f"\nDetailed results saved to {csv_path}")

if __name__ == "__main__":
    evaluate_rag_system()