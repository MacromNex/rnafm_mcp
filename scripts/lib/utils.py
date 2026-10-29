"""General utilities for RNA-FM MCP scripts.

Common functions extracted from use cases to minimize dependencies.
"""
from pathlib import Path
from typing import Union, Dict, Any, Optional
import sys
import importlib.util
import hashlib
import hmac
import os
import json


def eprint(*args, **kwargs) -> None:
    """Write progress and diagnostics without polluting stdio transports."""
    kwargs["file"] = sys.stderr
    print(*args, **kwargs)


CONFIG_SECTIONS = {
    "embeddings": {
        "model_type": ("model", "type"),
        "embedding_dim": ("model", "embedding_dim"),
        "device": ("model", "device"),
        "batch_size": ("processing", "batch_size"),
        "normalize": ("processing", "normalize"),
        "use_mock": ("processing", "use_mock"),
        "model_path": ("model", "path"),
    },
    "structure": {
        "threshold": ("prediction", "threshold"),
        "use_mock": ("prediction", "use_mock"),
        "output_formats": ("output", "formats"),
        "model_path": ("model", "path"),
        "backbone_path": ("model", "backbone_path"),
    },
    "classification": {
        "num_clusters": ("clustering", "num_clusters"),
        "pca_components": ("clustering", "pca_components"),
        "clustering_method": ("clustering", "method"),
        "use_mock": ("processing", "use_mock"),
        "embedding_dim": ("model", "embedding_dim"),
        "model_path": ("model", "path"),
    },
}

MODEL_HASH_ENV = {
    "rna-fm": "RNAFM_MODEL_SHA256",
    "mrna-fm": "RNAFM_MRNA_MODEL_SHA256",
    "ss": "RNAFM_SS_MODEL_SHA256",
}


def get_script_root() -> Path:
    """Get the root directory of the MCP project."""
    # This file is in scripts/lib/, so go up 2 levels
    return Path(__file__).parent.parent.parent


def get_repo_path() -> Path:
    """Get the path to the RNA-FM repository."""
    configured = os.environ.get("RNAFM_REPO")
    return Path(configured).expanduser() if configured else get_script_root() / "repo" / "RNA-FM"


def get_model_path(model_type: str = "rna-fm") -> Optional[Path]:
    """Resolve a local checkpoint from env vars without embedding credentials."""
    mapping = {
        "rna-fm": ("RNAFM_MODEL", "RNA-FM_pretrained.pth"),
        "mrna-fm": ("RNAFM_MRNA_MODEL", "mRNA-FM_pretrained.pth"),
        "ss": ("RNAFM_SS_MODEL", "RNA-FM-ResNet_PDB-All.pth"),
    }
    env_name, default_name = mapping[model_type]
    configured = os.environ.get(env_name)
    if configured:
        path = Path(configured).expanduser()
        return path if path.is_file() else None
    default = get_script_root() / "pretrained" / default_name
    return default if default.exists() else None


def require_model_path(model_type: str, explicit: Optional[Union[str, Path]] = None) -> str:
    """Return an existing local checkpoint or fail closed."""
    candidate = Path(explicit).expanduser() if explicit else get_model_path(model_type)
    if candidate is None or not candidate.is_file():
        raise RuntimeError(f"No existing local checkpoint configured for {model_type}")
    candidate = candidate.resolve()
    roots = [get_script_root().resolve()]
    configured_roots = os.environ.get("RNAFM_MODEL_ROOTS")
    if configured_roots:
        roots.extend(
            Path(item).expanduser().resolve()
            for item in configured_roots.split(os.pathsep)
            if item
        )
    for env_name in ("RNAFM_MODEL", "RNAFM_MRNA_MODEL", "RNAFM_SS_MODEL"):
        value = os.environ.get(env_name)
        if value:
            roots.append(Path(value).expanduser().resolve().parent)
    if not any(root == candidate or root in candidate.parents for root in roots):
        raise ValueError(f"Model path is outside allowed roots: {candidate}")
    verify_model_hash(candidate, model_type)
    return str(candidate)


def verify_model_hash(path: Union[str, Path], model_type: str) -> None:
    """Verify an optional expected SHA-256 before a checkpoint is loaded."""
    env_name = MODEL_HASH_ENV.get(model_type)
    if env_name is None:
        return
    expected = os.environ.get(env_name, "").strip().lower()
    if not expected:
        return
    if len(expected) != 64 or any(char not in "0123456789abcdef" for char in expected):
        raise ValueError(f"{env_name} must be a 64-character SHA-256 digest")

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if not hmac.compare_digest(actual, expected):
        raise ValueError(
            f"SHA-256 mismatch for {model_type} checkpoint: "
            f"expected {expected}, got {actual}"
        )


def lazy_import_fm():
    """Lazy import of RNA-FM module to minimize startup time.

    Returns:
        fm module or None if import fails
    """
    repo_path = str(get_repo_path())
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)

    try:
        import fm
        return fm
    except ImportError as e:
        eprint(f"Error importing RNA-FM: {e}")
        eprint(f"Please ensure RNA-FM repo is at: {repo_path}")
        eprint(f"And you're using the correct environment: mamba activate ./env_py38")
        return None


def validate_rna_sequence(sequence: str) -> bool:
    """Validate that a sequence contains only valid RNA nucleotides.

    Args:
        sequence: RNA sequence string

    Returns:
        True if valid, False otherwise
    """
    valid_chars = set('AUCG')
    return all(char in valid_chars for char in sequence.upper())


def sequence_stats(sequences: list) -> Dict[str, Any]:
    """Calculate statistics for a list of sequences.

    Args:
        sequences: List of (name, sequence) tuples

    Returns:
        Dict with statistics
    """
    if not sequences:
        return {}

    lengths = [len(seq) for _, seq in sequences]
    total_length = sum(lengths)

    # Count nucleotides across all sequences
    total_counts = {'A': 0, 'U': 0, 'G': 0, 'C': 0}
    for _, seq in sequences:
        for base in seq:
            if base in total_counts:
                total_counts[base] += 1

    gc_content = (total_counts['G'] + total_counts['C']) / total_length * 100 if total_length > 0 else 0

    return {
        'num_sequences': len(sequences),
        'total_length': total_length,
        'min_length': min(lengths) if lengths else 0,
        'max_length': max(lengths) if lengths else 0,
        'avg_length': total_length / len(lengths) if lengths else 0,
        'nucleotide_counts': total_counts,
        'gc_content_percent': gc_content
    }


def create_deterministic_seed(text: str) -> int:
    """Create a deterministic seed from text for reproducible results.

    Args:
        text: Input text

    Returns:
        Integer seed
    """
    return int(hashlib.md5(text.encode()).hexdigest()[:8], 16) % (2**32)


def merge_configs(default_config: Dict[str, Any],
                  user_config: Optional[Dict[str, Any]] = None,
                  **kwargs) -> Dict[str, Any]:
    """Merge configuration dictionaries with override precedence.

    Args:
        default_config: Default configuration
        user_config: User-provided config (optional)
        **kwargs: Individual parameter overrides

    Returns:
        Merged configuration
    """
    config = default_config.copy()
    if user_config:
        config.update(user_config)
    config.update(kwargs)
    return config


def normalize_config(user_config: Optional[Dict[str, Any]], kind: str) -> Dict[str, Any]:
    """Map documented nested JSON sections to flat runtime keys.

    Unknown keys are retained so callers can inspect them, but they do not
    silently masquerade as effective settings.
    """
    if not user_config:
        return {}
    if kind not in CONFIG_SECTIONS:
        raise ValueError(f"Unknown config kind: {kind}")

    normalized: Dict[str, Any] = {}
    for target, (section, key) in CONFIG_SECTIONS[kind].items():
        value = user_config.get(target)
        if value is None and isinstance(user_config.get(section), dict):
            value = user_config[section].get(key)
        if value is not None:
            normalized[target] = value

    # All three templates can place device at model.device or prediction.device.
    if "device" not in normalized:
        for section in ("model", "prediction", "processing"):
            section_config = user_config.get(section)
            value = section_config.get("device") if isinstance(section_config, dict) else None
            if value is not None:
                normalized["device"] = value
                break

    return normalized


def load_config_file(path: Union[str, Path], kind: str) -> Dict[str, Any]:
    """Load and normalize a documented JSON config file."""
    path = Path(path).expanduser().resolve()
    roots = os.environ.get("RNAFM_CONFIG_ROOTS")
    allowed = [get_script_root().resolve()]
    if roots:
        allowed.extend(
            Path(item).expanduser().resolve()
            for item in roots.split(os.pathsep)
            if item
        )
    if not any(root == path or root in path.parents for root in allowed):
        raise ValueError(f"Config path is outside allowed roots: {path}")
    if not path.is_file() or path.suffix.lower() != ".json":
        raise ValueError(f"Config must be an existing JSON file: {path}")
    if path.stat().st_size > 1_048_576:
        raise ValueError(f"Config file is too large: {path}")
    with path.open() as handle:
        return normalize_config(json.load(handle), kind)


def reject_mock_fallback(use_mock: bool, detail: str = "") -> None:
    """Fail closed when a caller explicitly requests the real model path."""
    if not use_mock:
        suffix = f": {detail}" if detail else ""
        raise RuntimeError(f"Real model path failed{suffix}")
