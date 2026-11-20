#!/usr/bin/env python3
"""
RNA-FM MCP Server

Provides both synchronous and asynchronous (submit) APIs for RNA analysis tools.

Features:
- RNA sequence embedding extraction
- Secondary structure prediction
- RNA sequence classification and clustering
- Job management for long-running tasks
- Batch processing support
"""

from fastmcp import FastMCP
from pathlib import Path
from typing import Optional, List
import sys
import os
import json
import uuid
import time
import subprocess
import tempfile

# Setup paths
SCRIPT_DIR = Path(__file__).parent.resolve()
MCP_ROOT = SCRIPT_DIR.parent
SCRIPTS_DIR = MCP_ROOT / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

from jobs.manager import job_manager, validate_output_dir
from loguru import logger

# Create MCP server
mcp = FastMCP("RNA-FM")


def _submit_job_or_error(**kwargs) -> dict:
    """Keep validation failures in the MCP tool error contract."""
    try:
        return job_manager.submit_job(**kwargs)
    except (OSError, ValueError) as exc:
        return {"status": "error", "error": str(exc)}


def _run_sync_embeddings_with_model_python(
    *,
    input_file: str,
    output_file: Optional[str],
    config_file: Optional[str],
    started: float,
) -> dict:
    import numpy as np

    model_python = os.environ.get("RNAFM_MODEL_PYTHON", sys.executable)
    destination = output_file or tempfile.mkdtemp(
        prefix="rnafm_sync_", dir=str(MCP_ROOT / "tmp")
    )
    destination_path = validate_output_dir(destination)
    cmd = [
        model_python,
        str(SCRIPTS_DIR / "rna_embeddings.py"),
        "--input",
        input_file,
        "--output",
        str(destination_path),
        "--no-mock",
    ]
    if config_file:
        cmd.extend(["--config", config_file])
    completed = subprocess.run(
        cmd,
        cwd=str(MCP_ROOT),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(
            f"Model-process embedding extraction failed with exit "
            f"{completed.returncode}: {detail[:1000]}"
        )
    shapes = {}
    for path in sorted(destination_path.glob("*_embeddings.npy")):
        array = np.load(path, allow_pickle=False)
        shapes[path.stem.removesuffix("_embeddings")] = list(array.shape)
    return {
        "status": "success",
        "num_sequences": len(shapes),
        "embeddings_shape": next(iter(shapes.values()), [0, 0]),
        "output_dir": str(destination_path),
        "processing_time": round(time.perf_counter() - started, 3),
        "metadata": {
            "input_file": input_file,
            "num_sequences": len(shapes),
            "embedding_type": "Real RNA-FM",
            "embedding_shapes": shapes,
            "execution_interpreter": model_python,
        },
    }


# ==============================================================================
# Job Management Tools (for async operations)
# ==============================================================================

@mcp.tool()
def get_job_status(job_id: str) -> dict:
    """
    Get the status of a submitted job.

    Args:
        job_id: The job ID returned from a submit_* function

    Returns:
        Dictionary with job status, timestamps, and any errors
    """
    return job_manager.get_job_status(job_id)


@mcp.tool()
def get_job_result(job_id: str) -> dict:
    """
    Get the results of a completed job.

    Args:
        job_id: The job ID of a completed job

    Returns:
        Dictionary with the job results or error if not completed
    """
    return job_manager.get_job_result(job_id)


@mcp.tool()
def get_job_log(job_id: str, tail: int = 50) -> dict:
    """
    Get log output from a running or completed job.

    Args:
        job_id: The job ID to get logs for
        tail: Number of lines from end (default: 50, use 0 for all)

    Returns:
        Dictionary with log lines and total line count
    """
    return job_manager.get_job_log(job_id, tail)


@mcp.tool()
def cancel_job(job_id: str) -> dict:
    """
    Cancel a running job.

    Args:
        job_id: The job ID to cancel

    Returns:
        Success or error message
    """
    return job_manager.cancel_job(job_id)


@mcp.tool()
def list_jobs(status: Optional[str] = None) -> dict:
    """
    List all submitted jobs.

    Args:
        status: Filter by status (pending, running, completed, failed, cancelled)

    Returns:
        List of jobs with their status
    """
    return job_manager.list_jobs(status)


# ==============================================================================
# RNA Embeddings Tools
# ==============================================================================

@mcp.tool()
def extract_rna_embeddings(
    input_file: str,
    output_file: Optional[str] = None,
    use_mock: Optional[bool] = None,
    config_file: Optional[str] = None
) -> dict:
    """
    Extract RNA sequence embeddings using RNA-FM (fast operation for small datasets).

    This is suitable for extracting embeddings from small RNA sequence files.
    For large datasets or when using real RNA-FM models, consider using
    submit_rna_embeddings for background processing.

    Args:
        input_file: Path to FASTA file with RNA sequences
        output_file: Optional output directory to save embeddings
        use_mock: Use mock embeddings instead of RNA-FM model (faster, for testing)
        config_file: Optional config file path

    Returns:
        Dictionary with:
        - status: "success" or "error"
        - embeddings_shape: Shape of extracted embeddings
        - num_sequences: Number of sequences processed
        - output_dir: Output directory path (if output_file provided)
        - processing_time: Time taken
        - error: Error message (if status is "error")

    Example:
        extract_rna_embeddings("examples/data/example.fasta", "results/embeddings")
    """
    started = time.perf_counter()
    from rna_embeddings import run_rna_embeddings
    try:
        if output_file:
            validate_output_dir(output_file)
        if use_mock is not True and os.environ.get("RNAFM_MODEL_PYTHON"):
            return _run_sync_embeddings_with_model_python(
                input_file=input_file,
                output_file=output_file,
                config_file=config_file,
                started=started,
            )
        options = {
            "input_file": input_file,
            "output_file": output_file,
            "config_file": config_file,
        }
        if use_mock is not None:
            options["use_mock"] = use_mock
        result = run_rna_embeddings(**options)
        elapsed = round(time.perf_counter() - started, 3)

        # Extract key information for MCP response
        embeddings = result.get('embeddings', {})
        metadata = result.get('metadata', {})

        # Calculate shape of embeddings
        if embeddings:
            # Get the first embedding to determine shape
            first_key = next(iter(embeddings.keys()))
            embedding_shape = list(embeddings[first_key].shape) if hasattr(embeddings[first_key], 'shape') else [0, 0]
        else:
            embedding_shape = [0, 0]

        return {
            "status": "success",
            "num_sequences": metadata.get('num_sequences', 0),
            "embeddings_shape": embedding_shape,
            "output_dir": result.get('output_dir'),
            "processing_time": elapsed,
            "metadata": metadata
        }

    except FileNotFoundError as e:
        return {"status": "error", "error": f"File not found: {e}"}
    except ValueError as e:
        return {"status": "error", "error": f"Invalid input: {e}"}
    except Exception as e:
        logger.error(f"RNA embeddings extraction failed: {e}")
        return {"status": "error", "error": str(e)}


@mcp.tool()
def submit_rna_embeddings(
    input_file: str,
    output_dir: Optional[str] = None,
    use_mock: Optional[bool] = None,
    config_file: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit RNA embedding extraction for background processing (large datasets).

    This operation extracts embeddings for large datasets that may take time.
    Suitable for hundreds of sequences or when using real RNA-FM models.

    Args:
        input_file: Path to FASTA file with RNA sequences
        output_dir: Directory to save outputs
        use_mock: Use mock embeddings (faster, for testing)
        config_file: Optional config file path
        job_name: Optional name for the job

    Returns:
        Dictionary with job_id for tracking. Use:
        - get_job_status(job_id) to check progress
        - get_job_result(job_id) to get results when completed
        - get_job_log(job_id) to see execution logs
    """
    script_path = str(SCRIPTS_DIR / "rna_embeddings.py")

    job_args = {
        "input": input_file,
        "config": config_file,
    }
    if use_mock is not None:
        job_args["use_mock"] = use_mock

    return _submit_job_or_error(
        script_path=script_path,
        args=job_args,
        job_name=job_name or "rna_embeddings",
        output_dir=output_dir,
    )


# ==============================================================================
# Secondary Structure Tools
# ==============================================================================

@mcp.tool()
def predict_secondary_structure(
    input_file: str,
    output_file: Optional[str] = None,
    threshold: Optional[float] = None,
    use_mock: Optional[bool] = None,
    formats: Optional[List[str]] = None,
    config_file: Optional[str] = None
) -> dict:
    """
    Predict RNA secondary structure (fast operation for small datasets).

    Predicts base-pairing patterns for RNA sequences using RNA-FM + ResNet
    or mock generation for testing.

    Args:
        input_file: Path to FASTA file with RNA sequences
        output_file: Optional output directory to save predictions
        threshold: Base-pair probability threshold (default: 0.5)
        use_mock: Use mock predictions instead of RNA-FM model (faster, for testing)
        formats: List of output formats: ["npy", "txt", "ct"] (default: all)
        config_file: Optional config file path

    Returns:
        Dictionary with:
        - status: "success" or "error"
        - num_sequences: Number of sequences processed
        - total_base_pairs: Total predicted base pairs
        - output_dir: Output directory path (if output_file provided)
        - processing_time: Time taken
        - error: Error message (if status is "error")

    Example:
        predict_secondary_structure("examples/data/example.fasta", "results/structures")
    """
    started = time.perf_counter()
    from secondary_structure import run_secondary_structure
    try:
        if output_file:
            validate_output_dir(output_file)
        options = {
            "input_file": input_file,
            "output_file": output_file,
            "config_file": config_file,
        }
        if threshold is not None:
            options["threshold"] = threshold
        if use_mock is not None:
            options["use_mock"] = use_mock
        if formats is not None:
            options["output_formats"] = formats
        result = run_secondary_structure(**options)
        elapsed = round(time.perf_counter() - started, 3)

        # Extract key information for MCP response
        metadata = result.get('metadata', {})

        return {
            "status": "success",
            "num_sequences": metadata.get('num_sequences', 0),
            "total_base_pairs": metadata.get('total_base_pairs', 0),
            "output_dir": result.get('output_dir'),
            "processing_time": elapsed,
            "metadata": metadata
        }

    except FileNotFoundError as e:
        return {"status": "error", "error": f"File not found: {e}"}
    except ValueError as e:
        return {"status": "error", "error": f"Invalid input: {e}"}
    except Exception as e:
        logger.error(f"Secondary structure prediction failed: {e}")
        return {"status": "error", "error": str(e)}


@mcp.tool()
def submit_secondary_structure(
    input_file: str,
    output_dir: Optional[str] = None,
    threshold: Optional[float] = None,
    use_mock: Optional[bool] = None,
    formats: Optional[List[str]] = None,
    config_file: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit secondary structure prediction for background processing.

    This operation predicts secondary structures for large datasets or when
    using real RNA-FM models that may take significant time.

    Args:
        input_file: Path to FASTA file with RNA sequences
        output_dir: Directory to save outputs
        threshold: Base-pair probability threshold (default: 0.5)
        use_mock: Use mock predictions (faster, for testing)
        formats: List of output formats: ["npy", "txt", "ct"] (default: all)
        config_file: Optional config file path
        job_name: Optional name for the job

    Returns:
        Dictionary with job_id for tracking the prediction job
    """
    script_path = str(SCRIPTS_DIR / "secondary_structure.py")

    job_args = {
        "input": input_file,
        "config": config_file,
    }
    if threshold is not None:
        job_args["threshold"] = threshold
    if use_mock is not None:
        job_args["use_mock"] = use_mock
    if formats is not None:
        job_args["formats"] = formats

    return _submit_job_or_error(
        script_path=script_path,
        args=job_args,
        job_name=job_name or "secondary_structure",
        output_dir=output_dir,
    )


# ==============================================================================
# RNA Classification Tools
# ==============================================================================

@mcp.tool()
def classify_rna_sequences(
    input_file: str,
    output_file: Optional[str] = None,
    num_clusters: Optional[int] = None,
    use_mock: Optional[bool] = None,
    pca_components: Optional[int] = None,
    config_file: Optional[str] = None
) -> dict:
    """
    Classify and cluster RNA sequences by functional families (fast operation).

    Uses RNA-FM embeddings and K-means clustering to group RNA sequences
    by functional similarity. Suitable for moderate-sized datasets.

    Args:
        input_file: Path to FASTA file with RNA sequences
        output_file: Optional output directory to save classifications
        num_clusters: Number of clusters for K-means (default: 3)
        use_mock: Use mock embeddings instead of RNA-FM (faster, for testing)
        pca_components: Number of PCA components for dimensionality reduction
        config_file: Optional config file path

    Returns:
        Dictionary with:
        - status: "success" or "error"
        - num_sequences: Number of sequences processed
        - num_clusters: Number of clusters created
        - cluster_sizes: List of cluster sizes
        - silhouette_score: Clustering quality score
        - output_dir: Output directory path (if output_file provided)
        - processing_time: Time taken
        - error: Error message (if status is "error")

    Example:
        classify_rna_sequences("examples/data/RF00005.fasta", "results/classification", num_clusters=2)
    """
    started = time.perf_counter()
    from rna_classification import run_rna_classification
    try:
        if output_file:
            validate_output_dir(output_file)
        options = {
            "input_file": input_file,
            "output_file": output_file,
            "config_file": config_file,
        }
        if num_clusters is not None:
            options["num_clusters"] = num_clusters
        if use_mock is not None:
            options["use_mock"] = use_mock
        if pca_components is not None:
            options["pca_components"] = pca_components
        result = run_rna_classification(**options)
        elapsed = round(time.perf_counter() - started, 3)

        # Extract key information for MCP response
        metadata = result.get('metadata', {})
        analysis = result.get('analysis', {})

        return {
            "status": "success",
            "num_sequences": metadata.get('num_sequences', 0),
            "num_clusters": analysis.get(
                'num_clusters', metadata.get('num_clusters', num_clusters)
            ),
            "cluster_sizes": [
                info["size"]
                for _, info in sorted(
                    (analysis.get('cluster_info') or {}).items(),
                    key=lambda item: int(item[0].rsplit("_", 1)[-1]),
                )
            ],
            "silhouette_score": metadata.get('silhouette_score', -1.0),
            "output_dir": result.get('output_dir'),
            "processing_time": elapsed,
            "metadata": metadata
        }

    except FileNotFoundError as e:
        return {"status": "error", "error": f"File not found: {e}"}
    except ValueError as e:
        return {"status": "error", "error": f"Invalid input: {e}"}
    except Exception as e:
        logger.error(f"RNA classification failed: {e}")
        return {"status": "error", "error": str(e)}


@mcp.tool()
def submit_rna_classification(
    input_file: str,
    output_dir: Optional[str] = None,
    num_clusters: Optional[int] = None,
    use_mock: Optional[bool] = None,
    pca_components: Optional[int] = None,
    config_file: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit RNA classification for background processing (large datasets).

    This operation classifies large RNA datasets that may take significant time,
    especially when using real RNA-FM models for embedding extraction.

    Args:
        input_file: Path to FASTA file with RNA sequences
        output_dir: Directory to save outputs
        num_clusters: Number of clusters for K-means (default: 3)
        use_mock: Use mock embeddings (faster, for testing)
        pca_components: Number of PCA components for dimensionality reduction
        config_file: Optional config file path
        job_name: Optional name for the job

    Returns:
        Dictionary with job_id for tracking the classification job
    """
    script_path = str(SCRIPTS_DIR / "rna_classification.py")

    job_args = {
        "input": input_file,
        "config": config_file,
    }
    if num_clusters is not None:
        job_args["clusters"] = num_clusters
    if use_mock is not None:
        job_args["use_mock"] = use_mock
    if pca_components is not None:
        job_args["pca_components"] = pca_components

    return _submit_job_or_error(
        script_path=script_path,
        args=job_args,
        job_name=job_name or "rna_classification",
        output_dir=output_dir,
    )


# ==============================================================================
# Batch Processing Tools
# ==============================================================================

@mcp.tool()
def submit_batch_rna_analysis(
    input_files: List[str],
    analysis_type: str = "all",
    output_dir: Optional[str] = None,
    use_mock: bool = True,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit batch RNA analysis (embeddings + structure + classification) for multiple files.

    Processes multiple RNA sequence files with comprehensive analysis.
    Runs embeddings extraction, structure prediction, and classification for each file.

    Args:
        input_files: List of FASTA files to analyze
        analysis_type: Type of analysis - "embeddings", "structure", "classification", or "all"
        output_dir: Directory to save all outputs
        use_mock: Use mock models for faster processing (recommended for testing)
        job_name: Optional name for the batch job

    Returns:
        Dictionary with job_id for tracking the batch analysis
    """
    if not input_files:
        return {"status": "error", "error": "No input files provided"}

    if analysis_type not in ["embeddings", "structure", "classification", "all"]:
        return {"status": "error", "error": "Invalid analysis_type. Must be 'embeddings', 'structure', 'classification', or 'all'"}

    # Keep inputs out of generated Python source; they arrive via the child env.
    script_content = """\
#!/usr/bin/env python3
import sys
import os
import hashlib
import subprocess
from pathlib import Path
import json

def run_script(script_name, input_file, output_dir, use_mock=True):
    \"\"\"Run a script as subprocess and return success status.\"\"\"
    try:
        scripts_dir = Path(os.environ['RNAFM_SCRIPTS_DIR'])
        script_path = scripts_dir / script_name

        cmd = [sys.executable, str(script_path), "--input", input_file, "--output", str(output_dir)]
        if use_mock:
            cmd.append("--use-mock")
        else:
            cmd.append("--no-mock")

        print(f"Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return {
            "status": "success",
            "output": result.stdout,
            "diagnostics": result.stderr,
        }

    except subprocess.CalledProcessError as e:
        return {"status": "error", "error": str(e), "stderr": e.stderr}
    except Exception as e:
        return {"status": "error", "error": str(e)}

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--inputs-file', required=True)
    parser.add_argument('--analysis-type', default='all')
    mock = parser.add_mutually_exclusive_group()
    mock.add_argument('--use-mock', dest='use_mock', action='store_true')
    mock.add_argument('--no-mock', dest='use_mock', action='store_false')
    parser.set_defaults(use_mock=True)
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(args.inputs_file) as handle:
        input_files = json.load(handle)
    results = []
    failed_count = 0
    selected_analyses = {
        'embeddings': args.analysis_type in ['embeddings', 'all'],
        'structure': args.analysis_type in ['structure', 'all'],
        'classification': args.analysis_type in ['classification', 'all'],
    }

    for i, input_file in enumerate(input_files):
        digest = hashlib.sha1(str(Path(input_file).resolve()).encode()).hexdigest()[:8]
        file_name = f"{Path(input_file).stem}_{digest}"
        file_output = output_dir / file_name
        file_output.mkdir(parents=True, exist_ok=True)

        print(f"Processing {i+1}/{len(input_files)}: {input_file}")

        file_results = {"input_file": input_file}

        if selected_analyses['embeddings']:
            result = run_script('rna_embeddings.py', input_file, str(file_output / 'embeddings'), args.use_mock)
            file_results['embeddings'] = result
            failed_count += result['status'] != 'success'

        if selected_analyses['structure']:
            result = run_script('secondary_structure.py', input_file, str(file_output / 'structure'), args.use_mock)
            file_results['structure'] = result
            failed_count += result['status'] != 'success'

        if selected_analyses['classification']:
            result = run_script('rna_classification.py', input_file, str(file_output / 'classification'), args.use_mock)
            file_results['classification'] = result
            failed_count += result['status'] != 'success'

        results.append(file_results)

    # Save summary
    with open(output_dir / 'batch_summary.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    with open(output_dir / 'batch_manifest.json', 'w') as f:
        json.dump(
            {
                'total_files': len(input_files),
                'total_steps': len(input_files) * sum(selected_analyses.values()),
                'failed_count': failed_count,
                'results_file': 'batch_summary.json',
            },
            f,
            indent=2,
        )

    print(f"Batch analysis completed. Results saved to {output_dir}")
    if failed_count:
        print(f"Batch analysis failed {failed_count} analysis step(s)", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
"""

    script_dir = Path(os.environ.get("RNAFM_BATCH_SCRIPT_DIR", MCP_ROOT / "tmp"))
    script_dir.mkdir(parents=True, exist_ok=True)
    batch_script_path = script_dir / f"temp_batch_script_{uuid.uuid4().hex}.py"
    batch_inputs_path = script_dir / f"batch_inputs_{uuid.uuid4().hex}.json"

    try:
        batch_script_path.write_text(script_content)
        batch_inputs_path.write_text(json.dumps(input_files))
        return job_manager.submit_job(
            script_path=str(batch_script_path),
            args={
                "inputs_file": str(batch_inputs_path),
                "analysis_type": analysis_type,
                "use_mock": use_mock
            },
            job_name=job_name or f"batch_analysis_{len(input_files)}_files",
            output_dir=output_dir,
            env={
                "RNAFM_SCRIPTS_DIR": str(SCRIPTS_DIR),
            },
            cleanup_paths=[str(batch_script_path), str(batch_inputs_path)],
        )
    except Exception as e:
        batch_script_path.unlink(missing_ok=True)
        batch_inputs_path.unlink(missing_ok=True)
        return {"status": "error", "error": f"Failed to submit batch job: {str(e)}"}


# ==============================================================================
# Entry Point
# ==============================================================================


def run_self_test() -> int:
    """Verify MCP discovery and a mock tool call without starting stdio."""
    import asyncio

    from fastmcp import Client

    async def check() -> dict:
        async with Client(mcp) as client:
            tools = await client.list_tools()
            result = await client.call_tool(
                "extract_rna_embeddings",
                {
                    "input_file": str(
                        MCP_ROOT / "examples/data/example.fasta"
                    ),
                    "use_mock": True,
                },
            )
            data = result.data
            passed = (
                len(tools) == 12
                and data.get("status") == "success"
                and data.get("processing_time", 0) > 0
            )
            return {
                "status": "pass" if passed else "fail",
                "tool_count": len(tools),
                "mock_tool_status": data.get("status"),
                "processing_time": data.get("processing_time"),
            }

    try:
        payload = asyncio.run(check())
    except Exception as exc:
        payload = {"status": "fail", "error": str(exc)}
    print(json.dumps(payload))
    return 0 if payload["status"] == "pass" else 1


if __name__ == "__main__":
    if "--test" in sys.argv[1:]:
        sys.exit(run_self_test())
    mcp.run()
