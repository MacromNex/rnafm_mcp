# RNA-FM MCP Integration Test Prompts

## Tool Discovery Tests

### Prompt 1: List All Tools
"What RNA-FM MCP tools are available? Give me a brief description of each."

### Prompt 2: Tool Details
"Explain how to use the extract_rna_embeddings tool, including all parameters."

### Prompt 3: Job Management Tools
"What tools are available for managing long-running jobs?"

## Sync Tool Tests

### Prompt 4: Basic RNA Embeddings
"Use extract_rna_embeddings with input_file='examples/data/example.fasta' and use_mock=true"

### Prompt 5: Custom Output Directory
"Run extract_rna_embeddings on examples/data/example.fasta with use_mock=true and save output to results/test_embeddings"

### Prompt 6: Secondary Structure Prediction
"Predict secondary structure for examples/data/example.fasta using use_mock=true"

### Prompt 7: RNA Classification
"Classify RNA sequences in examples/data/RF00001.fasta with num_clusters=2 and use_mock=true"

### Prompt 8: Error Handling
"Try running extract_rna_embeddings with a non-existent file '/fake/path.fasta'"

## Submit API Tests

### Prompt 9: Submit Long RNA Embeddings Task
"Submit a submit_rna_embeddings job for examples/data/RF00005.fasta with use_mock=true"

### Prompt 10: Check Job Status
"What's the status of job <job_id>?"

### Prompt 11: Get Results
"Show me the results of job <job_id>"

### Prompt 12: View Logs
"Show the last 30 lines of logs for job <job_id>"

### Prompt 13: List All Jobs
"List all jobs with status 'completed'"

### Prompt 14: Submit Secondary Structure Job
"Submit secondary structure prediction for examples/data/RF00001.fasta using submit_secondary_structure with use_mock=true"

### Prompt 15: Submit Classification Job
"Submit RNA classification for examples/data/RF00010.fasta with num_clusters=3 using submit_rna_classification with use_mock=true"

## Batch Processing Tests

### Prompt 16: Batch Submit Multiple Files
"Process multiple files in batch using submit_batch_rna_analysis: examples/data/example.fasta, examples/data/RF00001.fasta with analysis_type='embeddings' and use_mock=true"

### Prompt 17: Full Batch Analysis
"Run complete batch analysis (all types) on examples/data/example.fasta and examples/data/RF00001.fasta with use_mock=true"

### Prompt 18: Batch Results
"Get all results from batch job <batch_job_id>"

## End-to-End Scenarios

### Prompt 19: Full Workflow
"Analyze the RNA sequences in examples/data/example.fasta:
1. First extract embeddings using mock mode
2. Then predict secondary structure with mock mode
3. Finally classify the sequences with 2 clusters
4. Summarize all the results"

### Prompt 20: Conditional Processing
"If the file examples/data/RF00005.fasta has more than 10 sequences, submit it for batch processing. Otherwise, analyze it directly with sync tools."

### Prompt 21: Job Management Workflow
"Submit an RNA classification job for examples/data/RF00010.fasta, then:
1. Check its status every few seconds
2. When complete, get the results
3. If it fails, show me the error log"

### Prompt 22: Comparison Analysis
"Compare embeddings extracted from examples/data/example.fasta and examples/data/RF00001.fasta using mock mode. What are the key differences?"

### Prompt 23: Large Dataset Processing
"Process the large dataset examples/data/format_rnacentral_active.100.sample-Max50.fasta:
1. Submit embedding extraction as a background job
2. Monitor progress
3. When complete, submit classification as another job
4. Compare the timing of sync vs async approaches"

### Prompt 24: Error Recovery
"Submit a structure prediction job for examples/data/example.fasta. If it fails, show me the error log and suggest what might be wrong."

### Prompt 25: Multi-Step Pipeline
"Create a complete RNA analysis pipeline:
1. Extract embeddings from examples/data/RF00001.fasta
2. Use those embeddings for classification with 3 clusters
3. Predict secondary structure for the same sequences
4. Generate a summary report of all findings"

## Parameter Testing

### Prompt 26: Custom Parameters - Embeddings
"Extract RNA embeddings from examples/data/example.fasta with use_mock=true and specific config settings"

### Prompt 27: Custom Parameters - Structure
"Predict secondary structure for examples/data/example.fasta with threshold=0.7, use_mock=true, and formats=['txt', 'ct']"

### Prompt 28: Custom Parameters - Classification
"Classify examples/data/RF00005.fasta with num_clusters=5, pca_components=25, and use_mock=true"

## Stress Testing

### Prompt 29: Multiple Concurrent Jobs
"Submit 3 different jobs simultaneously:
1. Embeddings for examples/data/example.fasta
2. Structure for examples/data/RF00001.fasta
3. Classification for examples/data/RF00005.fasta
All with use_mock=true"

### Prompt 30: Job Cancellation
"Submit a long-running job, then cancel it before completion and verify the cancellation worked"

## Expected Responses Guide

### Successful Sync Tool Response:
```json
{
  "status": "success",
  "num_sequences": 5,
  "embeddings_shape": [5, 640],
  "output_dir": "results/test_embeddings",
  "processing_time": 1.2
}
```

### Successful Submit Response:
```json
{
  "status": "submitted",
  "job_id": "rna_embeddings_20241224_050315_abc123",
  "message": "Job submitted successfully"
}
```

### Job Status Response:
```json
{
  "job_id": "rna_embeddings_20241224_050315_abc123",
  "status": "completed",
  "submitted_at": "2024-12-24T05:03:15",
  "started_at": "2024-12-24T05:03:16",
  "completed_at": "2024-12-24T05:03:45"
}
```

### Error Response:
```json
{
  "status": "error",
  "error": "File not found: /fake/path.fasta"
}
```