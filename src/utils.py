import logging
import subprocess
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union


def setup_logging(cfg: dict, log_level: Union[str, None], log_file: Union[str, None]) -> logging.Logger:
    cfg_logging = (cfg or {}).get("logging", {}) or {}
    level_str = (log_level or cfg_logging.get("level") or "WARNING").upper()
    level_number = getattr(logging, level_str, logging.WARNING)

    logger = logging.getLogger("ProteinDesignPipeline")
    logger.setLevel(logging.DEBUG)

    # Avoid duplicate handlers if imported multiple times
    if logger.handlers:
        return logger

    fmt = cfg_logging.get("format") or "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    datefmt = cfg_logging.get("date_format") or "%Y-%m-%d %H:%M:%S"
    formatter = logging.Formatter(fmt=fmt, datefmt=datefmt)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level_number)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_str = log_file or cfg_logging.get("file") or "pipeline.log"
    if file_str:
        log_path = Path(file_str)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        max_bytes = int(cfg_logging.get("max_bytes", 25 * 1024 * 1024))
        backup_count = int(cfg_logging.get("backup_count", 5))
        file_handler = RotatingFileHandler(log_path, maxBytes=max_bytes, backupCount=backup_count)

        file_level = (cfg_logging.get("level") or "DEBUG").upper()
        file_level_number = getattr(logging, file_level, logging.DEBUG)

        file_handler.setLevel(file_level_number)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.debug("Logging initialized: level=%s file=%s", level_str, file_str)
    return logger



def get_container_cmd(
    *, #Keyword-Only Argument separator
    runner_type: str,
    image: str,
    mounts: Sequence[Tuple[str, str]],
    inner_cmd: Sequence[str],
    container_name: str,
    target_gpu_uuid: Optional[str] = None,
) -> List[str]:
   
    if runner_type == "docker":
        cmd: List[str] = ["docker", "run", "--rm", "--name", container_name]
        if target_gpu_uuid and "device=" in target_gpu_uuid:
            cmd.extend(["--gpus", target_gpu_uuid])
        else:
            cmd.extend(["--gpus", "all"])

        for src, dst in mounts:
            cmd.extend(["-v", f"{src}:{dst}"])

    elif runner_type == "apptainer":
        cmd = ["apptainer", "exec", "--nv"]
        for src, dst in mounts:
            cmd.extend(["-B", f"{src}:{dst}"])
    else:
        raise ValueError(f"Unsupported runner type: {runner_type}")

    cmd.append(image)
    cmd.extend(inner_cmd)
    return cmd


def run_container_safely(
    *,
    logger: logging.Logger,
    runner_type: str,
    cmd: Sequence[str],
    container_name: str,
) -> tuple[bytes, bytes]:
    
    proc = None
    stdout, stderr = b"", b""

    try:
        logger.info("Starting container: %s (runner=%s)", container_name, runner_type)
        logger.debug("Container command: %s", " ".join(map(str, cmd)))

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stdout, stderr = proc.communicate()

    except KeyboardInterrupt:
        logger.warning("KeyboardInterrupt: stopping container %s", container_name)

        if proc is not None:
            try:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
            except Exception:
                logger.exception("Failed while terminating process for %s", container_name)

        if runner_type == "docker" and container_name:
            subprocess.run(
                ["docker", "kill", container_name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        raise SystemExit(130)

    if proc is not None and proc.returncode != 0:
        logger.error("Container %s exited with code %d", container_name, proc.returncode)
        if stderr:
            logger.error("stderr:\n%s", stderr.decode(errors="replace"))
        raise subprocess.CalledProcessError(proc.returncode, list(cmd), output=stdout, stderr=stderr)

    logger.info("Container finished: %s", container_name)
    logger.debug("stdout:\n%s", stdout.decode(errors="replace") if stdout else "")
    return stdout, stderr