"""Job management for long-running RNA-FM tasks."""

import uuid
import subprocess
import threading
import time
import sys
import os
import signal
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List
from loguru import logger

from .store import JobStore, JobStatus


def validate_output_dir(output_dir: str) -> Path:
    """Validate a caller-provided output directory for all tool paths."""
    if not str(output_dir).strip():
        raise ValueError("Output directory must not be blank")
    candidate = Path(output_dir).expanduser().resolve()
    project_root = Path(__file__).resolve().parents[2]
    roots = [project_root]
    configured = os.environ.get("RNAFM_OUTPUT_ROOTS")
    if configured:
        roots.extend(
            Path(item).expanduser().resolve()
            for item in configured.split(os.pathsep)
            if item
        )
    if not any(root == candidate or root in candidate.parents for root in roots):
        raise ValueError(f"Output directory is outside allowed roots: {candidate}")
    if candidate == project_root:
        raise ValueError("Output directory must not be the project root")
    protected_dirs = {
        project_root / ".git",
        project_root / "configs",
        project_root / "examples",
        project_root / "patches",
        project_root / "reports",
        project_root / "scripts",
        project_root / "src",
        project_root / "tests",
    }
    if any(
        protected == candidate or protected in candidate.parents
        for protected in protected_dirs
    ):
        raise ValueError(
            f"Output directory is under a protected project directory: {candidate}"
        )
    if candidate.exists() and not candidate.is_dir():
        raise ValueError(f"Output path is not a directory: {candidate}")
    return candidate


class JobManager:
    """Manages asynchronous job execution for RNA-FM tasks."""

    def __init__(self, jobs_dir: Path = None):
        """Initialize job manager.

        Args:
            jobs_dir: Directory to store job data (default: ./jobs)
        """
        if jobs_dir is None:
            jobs_dir = Path(__file__).parent.parent.parent / "jobs"

        self.jobs_dir = jobs_dir
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.store = JobStore(self.jobs_dir)
        self._running_processes: Dict[str, subprocess.Popen] = {}
        self._cancelled_jobs = set()
        self._state_lock = threading.RLock()

        logger.info(f"JobManager initialized with jobs_dir: {self.jobs_dir}")

    def submit_job(
        self,
        script_path: str,
        args: Dict[str, Any],
        job_name: str = None,
        output_dir: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        cleanup_paths: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Submit a new job for background execution.

        Args:
            script_path: Path to the script to run
            args: Arguments to pass to the script
            job_name: Optional name for the job

        Returns:
            Dict with job_id and status
        """
        if output_dir is None and args.get("output_dir"):
            output_dir = str(args["output_dir"])
        if output_dir is not None:
            if not str(output_dir).strip():
                output_dir = None
            else:
                output_dir = str(self._validate_output_dir(output_dir))
        job_id = str(uuid.uuid4())[:8]
        job_dir = self.store.get_job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=True)

        # Create metadata
        metadata = {
            "job_id": job_id,
            "job_name": job_name or f"job_{job_id}",
            "script": script_path,
            "args": args,
            "requested_output_dir": output_dir,
            "status": JobStatus.PENDING.value,
            "submitted_at": datetime.now().isoformat(),
            "started_at": None,
            "completed_at": None,
            "error": None,
            "output_files": []
        }

        self.store.save_metadata(job_id, metadata)
        logger.info(f"Job {job_id} submitted: {script_path}")

        # Start job in background thread
        self._start_job_async(
            job_id,
            script_path,
            args,
            job_dir,
            output_dir,
            env,
            cleanup_paths,
        )

        return {
            "status": "submitted",
            "job_id": job_id,
            "message": f"Job submitted. Use get_job_status('{job_id}') to check progress."
        }

    def _start_job_async(
        self, job_id: str, script_path: str, args: Dict, job_dir: Path,
        output_dir: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        cleanup_paths: Optional[List[str]] = None,
    ):
        """Start job execution in background thread.

        Args:
            job_id: Job identifier
            script_path: Path to script to execute
            args: Script arguments
            job_dir: Job output directory
        """
        def run_job():
            try:
                self._execute_job(
                    job_id,
                    script_path,
                    args,
                    job_dir,
                    output_dir,
                    env,
                    cleanup_paths,
                )
            except Exception as e:
                logger.error(f"Job {job_id} execution failed: {e}")
                with self._state_lock:
                    metadata = self.store.load_metadata(job_id)
                    if (
                        metadata
                        and job_id not in self._cancelled_jobs
                        and metadata.get("status") != JobStatus.CANCELLED.value
                    ):
                        metadata["status"] = JobStatus.FAILED.value
                        metadata["error"] = f"Execution error: {str(e)}"
                        metadata["completed_at"] = datetime.now().isoformat()
                        self.store.save_metadata(job_id, metadata)
                self._cleanup_files(cleanup_paths)

        thread = threading.Thread(target=run_job, daemon=True)
        thread.start()

    def _validate_output_dir(self, output_dir: str) -> Path:
        return validate_output_dir(output_dir)

    def _execute_job(
        self, job_id: str, script_path: str, args: Dict, job_dir: Path,
        output_dir: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        cleanup_paths: Optional[List[str]] = None,
    ):
        """Execute the actual job.

        Args:
            job_id: Job identifier
            script_path: Path to script to execute
            args: Script arguments
            job_dir: Job output directory
        """
        output_path = job_dir / "output"
        preexisting_output_files = set()
        with self._state_lock:
            metadata = self.store.load_metadata(job_id)
            if (
                not metadata
                or job_id in self._cancelled_jobs
                or metadata.get("status") == JobStatus.CANCELLED.value
            ):
                self._cleanup_files(cleanup_paths)
                return

            metadata["status"] = JobStatus.RUNNING.value
            metadata["started_at"] = datetime.now().isoformat()
            self.store.save_metadata(job_id, metadata)

        try:
            requested_output = None
            # Build command
            cmd = [
                os.environ.get("RNAFM_MODEL_PYTHON", sys.executable),
                str(Path(script_path).resolve()),
            ]

            # Add arguments
            for key, value in args.items():
                if key == "output_dir":
                    continue
                if value is not None:
                    flag_name = f"--{key.replace('_', '-')}"
                    if isinstance(value, bool):
                        if value:
                            cmd.append(flag_name)
                        elif key == "use_mock":
                            cmd.append("--no-mock")
                    elif isinstance(value, (list, tuple)):
                        cmd.append(flag_name)
                        cmd.extend(str(item) for item in value)
                    else:
                        # Regular arguments: add flag and value
                        cmd.extend([flag_name, str(value)])

            # Set output directory
            requested_output = (
                self._validate_output_dir(output_dir) if output_dir else None
            )
            output_path = requested_output or job_dir / "output"
            output_path.mkdir(parents=True, exist_ok=True)
            preexisting_output_files = self._snapshot_output_files(output_path)
            cmd.extend(["--output", str(output_path)])

            # Setup logging
            log_file = job_dir / "job.log"
            logger.info(f"Starting job {job_id}: {' '.join(cmd)}")

            # Execute command
            with open(log_file, 'w') as log:
                with self._state_lock:
                    current = self.store.load_metadata(job_id)
                    if (
                        job_id in self._cancelled_jobs
                        or not current
                        or current.get("status") == JobStatus.CANCELLED.value
                    ):
                        return
                    process = subprocess.Popen(
                        cmd,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        cwd=str(Path.cwd()),
                        env={**os.environ, **(env or {})},
                        start_new_session=(os.name == "posix"),
                    )
                    self._running_processes[job_id] = process

                # Wait for completion
                return_code = process.wait()

            with self._state_lock:
                if job_id in self._cancelled_jobs:
                    return
                current = self.store.load_metadata(job_id)
                if current is not None:
                    metadata = current
                if metadata.get("status") == JobStatus.CANCELLED.value:
                    return

            if return_code == 0:
                metadata["status"] = JobStatus.COMPLETED.value
                metadata["output_files"] = self._collect_output_files(
                    output_path, preexisting_output_files
                )
                logger.info(f"Job {job_id} completed successfully")
            else:
                metadata["status"] = JobStatus.FAILED.value
                metadata["error"] = f"Process exited with code {return_code}"
                logger.error(f"Job {job_id} failed with return code {return_code}")

        except Exception as e:
            with self._state_lock:
                latest = self.store.load_metadata(job_id) or metadata
                if (
                    job_id not in self._cancelled_jobs
                    and latest.get("status") != JobStatus.CANCELLED.value
                ):
                    latest["status"] = JobStatus.FAILED.value
                    latest["error"] = str(e)
                    self.store.save_metadata(job_id, latest)
                    metadata = latest
            logger.error(f"Job {job_id} failed: {e}")

        finally:
            with self._state_lock:
                if job_id in self._cancelled_jobs:
                    self._running_processes.pop(job_id, None)
                else:
                    latest = self.store.load_metadata(job_id) or metadata
                    latest["output_directory"] = str(output_path)
                    latest["requested_output_dir"] = (
                        str(requested_output) if requested_output else None
                    )
                    if latest.get("status") != JobStatus.CANCELLED.value:
                        metadata["output_directory"] = str(output_path)
                        metadata["requested_output_dir"] = (
                            str(requested_output) if requested_output else None
                        )
                        metadata["completed_at"] = datetime.now().isoformat()
                        self.store.save_metadata(job_id, metadata)
                    else:
                        self.store.save_metadata(job_id, latest)
                    self._running_processes.pop(job_id, None)
                self._cleanup_files(cleanup_paths)

    def _cleanup_files(self, paths: Optional[List[str]]) -> None:
        for raw_path in paths or []:
            try:
                Path(raw_path).expanduser().unlink(missing_ok=True)
            except OSError as exc:
                logger.warning(
                    f"Failed to remove temporary job file {raw_path}: {exc}"
                )

    def _snapshot_output_files(self, output_dir: Path) -> set:
        """Return files present before a job writes to an external directory."""
        return {
            str(file_path.relative_to(output_dir))
            for file_path in output_dir.rglob("*")
            if file_path.is_file()
        }

    def _collect_output_files(
        self, output_dir: Path, exclude: Optional[set] = None
    ) -> list:
        """Collect list of output files created by the job.

        Args:
            output_dir: Job output directory

        Returns:
            List of output file paths relative to output_dir
        """
        if not output_dir.exists():
            return []

        output_files = []
        excluded = exclude or set()
        for file_path in output_dir.rglob("*"):
            if file_path.is_file():
                relative_path = file_path.relative_to(output_dir)
                relative_name = str(relative_path)
                if relative_name not in excluded:
                    output_files.append(relative_name)

        return sorted(output_files)

    def get_job_status(self, job_id: str) -> Dict[str, Any]:
        """Get status of a submitted job.

        Args:
            job_id: Job identifier

        Returns:
            Dictionary with job status information
        """
        metadata = self.store.load_metadata(job_id)
        if not metadata:
            return {"status": "error", "error": f"Job {job_id} not found"}

        result = {
            "job_id": job_id,
            "job_name": metadata.get("job_name"),
            "status": metadata["status"],
            "submitted_at": metadata.get("submitted_at"),
            "started_at": metadata.get("started_at"),
            "completed_at": metadata.get("completed_at"),
        }

        if metadata["status"] == JobStatus.FAILED.value:
            result["error"] = metadata.get("error")

        if metadata["status"] == JobStatus.COMPLETED.value:
            result["output_files"] = metadata.get("output_files", [])

        return result

    def get_job_result(self, job_id: str) -> Dict[str, Any]:
        """Get results of a completed job.

        Args:
            job_id: Job identifier

        Returns:
            Dictionary with job results or error
        """
        metadata = self.store.load_metadata(job_id)
        if not metadata:
            return {"status": "error", "error": f"Job {job_id} not found"}

        if metadata["status"] != JobStatus.COMPLETED.value:
            return {
                "status": "error",
                "error": f"Job not completed. Current status: {metadata['status']}"
            }

        job_dir = self.store.get_job_dir(job_id)
        output_dir = Path(metadata.get("output_directory") or job_dir / "output")

        result = {
            "status": "success",
            "job_id": job_id,
            "job_name": metadata.get("job_name"),
            "completed_at": metadata.get("completed_at"),
            "output_directory": str(output_dir),
            "output_files": metadata.get("output_files", [])
        }

        return result

    def get_job_log(self, job_id: str, tail: int = 50) -> Dict[str, Any]:
        """Get log output from a job.

        Args:
            job_id: Job identifier
            tail: Number of lines from end (0 for all lines)

        Returns:
            Dictionary with log content
        """
        job_dir = self.store.get_job_dir(job_id)
        log_file = job_dir / "job.log"

        if not log_file.exists():
            return {"status": "error", "error": f"Log not found for job {job_id}"}

        try:
            with open(log_file) as f:
                lines = f.readlines()

            if tail > 0:
                log_lines = lines[-tail:]
            else:
                log_lines = lines

            return {
                "status": "success",
                "job_id": job_id,
                "log_lines": [line.rstrip() for line in log_lines],
                "total_lines": len(lines)
            }

        except Exception as e:
            return {"status": "error", "error": f"Failed to read log: {str(e)}"}

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        """Cancel a running job.

        Args:
            job_id: Job identifier

        Returns:
            Success or error message
        """
        with self._state_lock:
            process = self._running_processes.get(job_id)

        if process is not None:
            # A registered child process owns the cancellation.
            try:
                with self._state_lock:
                    self._cancelled_jobs.add(job_id)
                    if os.name == "posix":
                        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                    else:
                        process.terminate()

                    # Wait a bit for graceful termination
                    time.sleep(1)
                    if process.poll() is None:
                        if os.name == "posix":
                            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                        else:
                            process.kill()

                    # Update metadata while holding the state lock so the worker
                    # cannot overwrite the terminal cancellation status.
                    metadata = self.store.load_metadata(job_id)
                    if metadata:
                        metadata["status"] = JobStatus.CANCELLED.value
                        metadata["completed_at"] = datetime.now().isoformat()
                        self.store.save_metadata(job_id, metadata)

                    self._running_processes.pop(job_id, None)
                logger.info(f"Job {job_id} cancelled")
                return {"status": "success", "message": f"Job {job_id} cancelled"}

            except Exception as e:
                logger.error(f"Failed to cancel job {job_id}: {e}")
                return {"status": "error", "error": f"Failed to cancel job: {str(e)}"}

        else:
            with self._state_lock:
                metadata = self.store.load_metadata(job_id)
                if not metadata:
                    return {"status": "error", "error": f"Job {job_id} not found"}

                current_status = metadata.get("status")
                if current_status in [
                    JobStatus.COMPLETED.value,
                    JobStatus.FAILED.value,
                    JobStatus.CANCELLED.value,
                ]:
                    return {
                        "status": "error",
                        "error": f"Job {job_id} is already {current_status}",
                    }
                if current_status in [
                    JobStatus.PENDING.value,
                    JobStatus.RUNNING.value,
                ]:
                    self._cancelled_jobs.add(job_id)
                    metadata["status"] = JobStatus.CANCELLED.value
                    metadata["completed_at"] = datetime.now().isoformat()
                    metadata["error"] = (
                        "Cancelled before execution; no live process was "
                        "owned by this server"
                    )
                    self.store.save_metadata(job_id, metadata)
                    return {
                        "status": "success",
                        "message": f"Job {job_id} cancelled",
                    }
                return {
                    "status": "error",
                    "error": f"Job {job_id} is not currently running",
                }

    def list_jobs(self, status: Optional[str] = None) -> Dict[str, Any]:
        """List all jobs, optionally filtered by status.

        Args:
            status: Optional status filter

        Returns:
            Dictionary with job list
        """
        try:
            jobs_data = self.store.list_jobs(status)

            # Format for display
            jobs = []
            for metadata in jobs_data:
                job_info = {
                    "job_id": metadata["job_id"],
                    "job_name": metadata.get("job_name"),
                    "status": metadata["status"],
                    "submitted_at": metadata.get("submitted_at"),
                    "script": metadata.get("script", "").split("/")[-1]  # Just filename
                }
                jobs.append(job_info)

            return {"status": "success", "jobs": jobs, "total": len(jobs)}

        except Exception as e:
            logger.error(f"Failed to list jobs: {e}")
            return {"status": "error", "error": f"Failed to list jobs: {str(e)}"}


# Global job manager instance
job_manager = JobManager()
