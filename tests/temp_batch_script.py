
#!/usr/bin/env python3
import sys
import os
from pathlib import Path

# Add scripts directory to path
scripts_dir = Path(__file__).parent.parent / 'scripts'
sys.path.insert(0, str(scripts_dir))

from rna_embeddings import run_rna_embeddings
from secondary_structure import run_secondary_structure
from rna_classification import run_rna_classification

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--analysis-type', default='all')
    parser.add_argument('--use-mock', action='store_true')
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_files = ['examples/data/example.fasta', 'examples/data/RF00001.fasta']
    results = []

    for i, input_file in enumerate(input_files):
        file_name = Path(input_file).stem
        file_output = output_dir / file_name

        print(f"Processing {i+1}/{len(input_files)}: {input_file}")

        file_results = {"input_file": input_file}

        if args.analysis_type in ['embeddings', 'all']:
            try:
                embed_result = run_rna_embeddings(input_file, str(file_output / 'embeddings'), use_mock=args.use_mock)
                file_results['embeddings'] = embed_result
            except Exception as e:
                file_results['embeddings_error'] = str(e)

        if args.analysis_type in ['structure', 'all']:
            try:
                struct_result = run_secondary_structure(input_file, str(file_output / 'structure'), use_mock=args.use_mock)
                file_results['structure'] = struct_result
            except Exception as e:
                file_results['structure_error'] = str(e)

        if args.analysis_type in ['classification', 'all']:
            try:
                classif_result = run_rna_classification(input_file, str(file_output / 'classification'), use_mock=args.use_mock)
                file_results['classification'] = classif_result
            except Exception as e:
                file_results['classification_error'] = str(e)

        results.append(file_results)

    # Save summary
    import json
    with open(output_dir / 'batch_summary.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print(f"Batch analysis completed. Results saved to {output_dir}")

if __name__ == "__main__":
    main()
