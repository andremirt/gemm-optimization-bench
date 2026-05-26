import psutil


def read_process_rss_mb(pid: int) -> float | None:
    try:
        process = psutil.Process(pid)
        return process.memory_info().rss / 1024**2
    except psutil.NoSuchProcess:
        return None
