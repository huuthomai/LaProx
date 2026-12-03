import os
import json
import argparse
import csv
import numpy as np

from metrics import (
    qa_f1_score,
    rouge_score,
    classification_score,
    retrieval_score,
    count_score,
    code_sim_score,
)

dataset2metric = {
    "narrativeqa": qa_f1_score,
    "qasper": qa_f1_score,
    "multifieldqa_en": qa_f1_score,
    "hotpotqa": qa_f1_score,
    "2wikimqa": qa_f1_score,
    "musique": qa_f1_score,
    "gov_report": rouge_score,
    "qmsum": rouge_score,
    "multi_news": rouge_score,
    "trec": classification_score,
    "triviaqa": qa_f1_score,
    "samsum": rouge_score,
    "passage_retrieval_en": retrieval_score,
    "passage_count": count_score,
    "lcc": code_sim_score,
    "repobench-p": code_sim_score,
}

def parse_args(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', type=str, required=True)
    parser.add_argument('--longbench_e', action='store_true', help="Evaluate on LongBench-E")
    return parser.parse_args(args)

def scorer_e(dataset, predictions, answers, lengths, all_classes):
    scores = {"0-4k": [], "4-8k": [], "8k+": []}
    for (prediction, ground_truths, length) in zip(predictions, answers, lengths):
        score = 0.
        if dataset in ["trec", "triviaqa", "samsum"]:
            prediction = prediction.lstrip('\n').split('\n')[0]
        for ground_truth in ground_truths:
            score = max(score, dataset2metric[dataset](prediction, ground_truth, all_classes=all_classes))
        if length < 4000:
            scores["0-4k"].append(score)
        elif length < 8000:
            scores["4-8k"].append(score)
        else:
            scores["8k+"].append(score)
    for key in scores.keys():
        scores[key] = round(100 * np.mean(scores[key]), 2) if scores[key] else None
    return scores

def scorer(dataset, predictions, answers, all_classes):
    total_score = 0.
    for (prediction, ground_truths) in zip(predictions, answers):
        score = 0.
        if dataset in ["trec", "triviaqa", "samsum"]:
            prediction = prediction.lstrip('\n').split('\n')[0]
        for ground_truth in ground_truths:
            score = max(score, dataset2metric[dataset](prediction, ground_truth, all_classes=all_classes))
        total_score += score
    return round(100 * total_score / len(predictions), 2)

def main(args):
    dataset_list = [
        "narrativeqa",
        "qasper",
        "multifieldqa_en",
        "hotpotqa",
        "2wikimqa",
        "musique",
        "gov_report",
        "qmsum",
        "multi_news",
        "trec",
        "triviaqa",
        "samsum",
        "passage_count",
        "passage_retrieval_en",
        "lcc",
        "repobench-p"
        ]
    
    methods = ["FullKV", "SnapKV", "LaProx"]
    results_list = [["dataset"]] + [[method] for method in methods]
    
    for dataset in dataset_list:
        results_list[0].append(dataset)
        scores = {}
        output_dir = os.path.join(args.results_dir, dataset)
        for idx, method in enumerate(methods):
            eval_file = os.path.join(output_dir, f"{method}.json")
            try:
                predictions, answers, lengths = [], [], []
                all_classes = []
                with open(eval_file, "r", encoding="utf-8") as f:
                    for line_number, line in enumerate(f, 1):
                        try:
                            data = json.loads(line)
                            prediction = data["pred"]
                            ground_truths = data["answers"]
                            classes = data["all_classes"]
                            length = data["length"] if args.longbench_e else None
                        except (ValueError, KeyError, TypeError) as error:
                            print(f"Skipping {eval_file}:{line_number}: {error}")
                        else:
                            predictions.append(prediction)
                            answers.append(ground_truths)
                            all_classes = classes
                            if args.longbench_e:
                                lengths.append(length)
                if args.longbench_e:
                    if not predictions:
                        raise ValueError("No valid predictions")
                    score = scorer_e(dataset, predictions, answers, lengths, all_classes)
                else:
                    score = scorer(dataset, predictions, answers, all_classes)
            except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as error:
                score = -1
                print(f"dataset {dataset} method {method}: {error}")
            else:
                print(f"dataset {dataset} method {method} score {score}")
            results_list[idx + 1].append(score)
            scores[method] = score

        if os.path.isdir(output_dir):
            with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as f:
                json.dump(scores, f, ensure_ascii=False, indent=4)

    with open(os.path.join(args.results_dir, "results.csv"), 'w', newline='') as fp:
        writer = csv.writer(fp)
        writer.writerows(results_list)


if __name__ == '__main__':
    main(parse_args())
